"""Three small clean datasets, generated in code from a fixed seed.

Each comes with a :class:`DatasetSpec` describing what "clean" means for it
(key, value domains, date formats, category sets, foreign keys). The injector
uses that description to decide where each kind of error can go.

The clean data is deliberately not trivial to write rules for: every dataset
has an optional column that is mostly empty, and ``orders.unit_price`` is
heavy-tailed, so naive "no nulls anywhere" or outlier rules produce false
positives.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

CLEAN_SEED = 20240501


@dataclass
class DatasetSpec:
    name: str
    frame: pd.DataFrame  # object dtype: text cells, None for null
    key: str  # unique identifier column
    required: list[str]  # columns with no nulls in clean data
    ranges: dict[str, tuple[float, float, bool]]  # column -> (low, high, is_integer)
    dates: dict[str, str]  # column -> strftime format
    categories: dict[str, list[str]]  # column -> allowed values
    foreign_keys: dict[str, tuple[str, str]] = field(default_factory=dict)  # col -> (file, col)
    references: dict[str, pd.DataFrame] = field(default_factory=dict)  # file name -> frame


def _frame(columns: dict[str, list]) -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in columns.items()})


def _dates(rng: np.random.Generator, n: int, start: datetime, days: int, fmt: str) -> list[str]:
    seconds = rng.integers(0, days * 86400, size=n)
    return [(start + timedelta(seconds=int(s))).strftime(fmt) for s in seconds]


def _optional(rng: np.random.Generator, n: int, prefix: str, present: float) -> list[str | None]:
    codes = rng.integers(1000, 9999, size=n)
    return [f"{prefix}{c}" if rng.random() < present else None for c in codes]


FIRST = ["Ana", "Ben", "Chloe", "Dev", "Elif", "Farid", "Grace", "Hugo", "Ines", "Jonas",
         "Keiko", "Liam", "Mina", "Noor", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara"]  # fmt: skip
LAST = ["Alvarez", "Baker", "Chen", "Dubois", "Eze", "Fischer", "Garcia", "Haddad", "Ito",
        "Jensen", "Khan", "Lopez", "Meyer", "Novak", "Okafor", "Patel", "Rossi", "Silva"]  # fmt: skip
COUNTRIES = ["US", "GB", "DE", "FR", "IN", "BR", "JP"]
PLANS = ["free", "basic", "pro", "enterprise"]
ORDER_STATUS = ["pending", "shipped", "delivered", "cancelled", "returned"]
READING_STATUS = ["ok", "warn", "error"]


def _customer_frame(rng: np.random.Generator, n: int) -> pd.DataFrame:
    ids = [f"C{i:04d}" for i in range(1, n + 1)]
    first = rng.choice(FIRST, size=n)
    last = rng.choice(LAST, size=n)
    return _frame(
        {
            "customer_id": ids,
            "name": [f"{f} {s}" for f, s in zip(first, last, strict=True)],
            "email": [
                f"{f.lower()}.{s.lower()}{i}@example.com"
                for i, (f, s) in enumerate(zip(first, last, strict=True), 1)
            ],
            "country": list(
                rng.choice(COUNTRIES, size=n, p=[0.3, 0.15, 0.15, 0.1, 0.15, 0.1, 0.05])
            ),
            "signup_date": _dates(rng, n, datetime(2021, 1, 1), 4 * 365, "%Y-%m-%d"),
            "age": [str(v) for v in rng.integers(18, 91, size=n)],
            "plan": list(rng.choice(PLANS, size=n, p=[0.5, 0.25, 0.2, 0.05])),
            "referral_code": _optional(rng, n, "REF", present=0.35),
        }
    )


def customers(n: int = 300) -> DatasetSpec:
    rng = np.random.default_rng(CLEAN_SEED)
    return DatasetSpec(
        name="customers",
        frame=_customer_frame(rng, n),
        key="customer_id",
        required=["customer_id", "name", "email", "country", "signup_date", "age", "plan"],
        ranges={"age": (18, 90, True)},
        dates={"signup_date": "%Y-%m-%d"},
        categories={"country": COUNTRIES, "plan": PLANS},
    )


def orders(n: int = 400) -> DatasetSpec:
    rng = np.random.default_rng(CLEAN_SEED + 1)
    reference = _customer_frame(np.random.default_rng(CLEAN_SEED), 150)[
        ["customer_id", "name", "country"]
    ]
    prices = np.clip(rng.lognormal(mean=3.2, sigma=1.0, size=n), 1.0, 2000.0)
    frame = _frame(
        {
            "order_id": [str(v) for v in range(10001, 10001 + n)],
            "customer_id": list(rng.choice(reference["customer_id"], size=n)),
            "order_date": _dates(rng, n, datetime(2023, 1, 1), 2 * 365, "%Y-%m-%d"),
            "quantity": [str(v) for v in np.clip(rng.geometric(0.35, size=n), 1, 20)],
            "unit_price": [f"{v:.2f}" for v in prices],
            "status": list(rng.choice(ORDER_STATUS, size=n, p=[0.1, 0.2, 0.55, 0.1, 0.05])),
            "coupon_code": _optional(rng, n, "SAVE", present=0.2),
        }
    )
    return DatasetSpec(
        name="orders",
        frame=frame,
        key="order_id",
        required=["order_id", "customer_id", "order_date", "quantity", "unit_price", "status"],
        ranges={"quantity": (1, 20, True), "unit_price": (1.0, 2000.0, False)},
        dates={"order_date": "%Y-%m-%d"},
        categories={"status": ORDER_STATUS},
        foreign_keys={"customer_id": ("customers.csv", "customer_id")},
        references={"customers.csv": reference},
    )


def sensor_readings(n: int = 500) -> DatasetSpec:
    rng = np.random.default_rng(CLEAN_SEED + 2)
    devices = _frame(
        {
            "device_id": [f"D{i:02d}" for i in range(1, 21)],
            "location": list(rng.choice(["lab", "warehouse", "roof", "office"], size=20)),
        }
    )
    frame = _frame(
        {
            "reading_id": [str(v) for v in range(1, n + 1)],
            "device_id": list(rng.choice(devices["device_id"], size=n)),
            "recorded_at": _dates(rng, n, datetime(2024, 3, 1), 30, "%Y-%m-%d %H:%M:%S"),
            "temperature_c": [f"{v:.1f}" for v in np.clip(rng.normal(21, 6, size=n), -10, 50)],
            "humidity_pct": [f"{v:.1f}" for v in np.clip(rng.normal(45, 15, size=n), 0, 100)],
            "battery_pct": [str(v) for v in rng.integers(5, 101, size=n)],
            "status": list(rng.choice(READING_STATUS, size=n, p=[0.85, 0.1, 0.05])),
            "maintenance_note": _optional(rng, n, "TICKET-", present=0.08),
        }
    )
    return DatasetSpec(
        name="sensor_readings",
        frame=frame,
        key="reading_id",
        required=[
            "reading_id",
            "device_id",
            "recorded_at",
            "temperature_c",
            "humidity_pct",
            "battery_pct",
            "status",
        ],  # fmt: skip
        ranges={
            "temperature_c": (-40.0, 60.0, False),
            "humidity_pct": (0.0, 100.0, False),
            "battery_pct": (0, 100, True),
        },
        dates={"recorded_at": "%Y-%m-%d %H:%M:%S"},
        categories={"status": READING_STATUS},
        foreign_keys={"device_id": ("devices.csv", "device_id")},
        references={"devices.csv": devices},
    )


DATASETS: dict[str, Callable[[], DatasetSpec]] = {
    "customers": customers,
    "orders": orders,
    "sensor_readings": sensor_readings,
}
