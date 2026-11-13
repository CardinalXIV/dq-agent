"""Seeded, labelled error injection.

``inject_errors`` takes a clean dataset and returns a dirty copy plus the
ground truth: one record per corrupted cell, saying which row and column were
changed, how, and what the value was before. The same seed always produces
the same dirty file.

Rules of the injection:

* Each cell receives at most one error, so every ground-truth entry is
  attributable to exactly one error type.
* Duplicates are whole-row copies inserted at a random position. The labelled
  cell is the key of the *later* occurrence, matching ``unique`` semantics.
* Rows are identified by zero-based position in the written CSV, the same
  ``_row`` number the tools report.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from server.rules import matches_date_format

from .datasets import DatasetSpec

ERROR_TYPES = ("null", "duplicate", "out_of_range", "bad_date", "invalid_category", "broken_fk")

ALT_DATE_FORMATS = (
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%b %d, %Y",
    "%Y%m%d",
    "%d.%m.%y",
)


@dataclass(frozen=True)
class InjectedError:
    row: int
    column: str
    error_type: str
    original: str | None
    injected: str | None


@dataclass
class Injection:
    frame: pd.DataFrame
    truth: list[InjectedError]


def _bad_date(value: str, fmt: str, rng: np.random.Generator) -> str:
    """Rewrite a valid date so it no longer matches ``fmt``."""
    parsed = datetime.strptime(value, fmt)
    for _ in range(20):
        if rng.random() < 0.25:
            # An impossible calendar date in the right-looking layout.
            candidate = parsed.strftime(fmt.replace("%m", "13", 1))
        else:
            candidate = parsed.strftime(str(rng.choice(ALT_DATE_FORMATS)))
        if not matches_date_format(candidate, fmt):
            return candidate
    return "not a date"


def _bad_category(value: str, allowed: list[str], rng: np.random.Generator) -> str:
    """A value outside the allowed set: wrong case, a typo, or a placeholder."""
    options = [
        value.upper() if value != value.upper() else value.lower(),
        value.capitalize() if value != value.capitalize() else value.swapcase(),
        value[:-1],  # dropped last character
        value[1] + value[0] + value[2:] if len(value) > 1 else value + value,  # transposition
        f"{value}x",
        "unknown",
        "N/A",
    ]
    options = [o for o in options if o and o.strip() and o not in allowed]
    return str(rng.choice(options))


def _out_of_range(low: float, high: float, is_int: bool, rng: np.random.Generator) -> str:
    """A value outside [low, high]: anywhere from just outside to several spans away."""
    span = max(high - low, 1.0)
    distance = span * rng.uniform(0.05, 3.0)
    value = high + distance if rng.random() < 0.6 else low - distance
    if is_int:
        value = int(np.ceil(value)) if value > high else int(np.floor(value))
        return str(value)
    return f"{value:.2f}"


def _orphan_key(reference: pd.Series, rng: np.random.Generator) -> str:
    """An identifier shaped like the reference keys but absent from them."""
    existing = set(reference)
    sample = str(reference.iloc[0])
    match = re.search(r"(\d+)$", sample)
    if not match:
        return f"{sample}_missing"
    prefix, width = sample[: match.start()], len(match.group(1))
    top = max(int(re.search(r"(\d+)$", str(v)).group(1)) for v in reference)
    while True:
        candidate = f"{prefix}{top + int(rng.integers(1, 500)):0{width}d}"
        if candidate not in existing:
            return candidate


def inject_errors(
    spec: DatasetSpec,
    seed: int,
    rate: float = 0.03,
    kinds: tuple[str, ...] = ERROR_TYPES,
) -> Injection:
    """Corrupt roughly ``rate`` of the rows with each applicable error type."""
    unknown = set(kinds) - set(ERROR_TYPES)
    if unknown:
        raise ValueError(f"unknown error types: {sorted(unknown)}")
    rng = np.random.default_rng(seed)
    df = spec.frame.copy().reset_index(drop=True)
    per_kind = max(1, round(rate * len(df)))
    truth: list[InjectedError] = []
    used: set[tuple[int, str]] = set()

    if "duplicate" in kinds:
        order = list(range(len(df)))
        sources = [int(s) for s in rng.choice(len(df), size=per_kind, replace=False)]
        for source in sources:
            order.insert(int(rng.integers(0, len(order) + 1)), source)
        df = df.iloc[order].reset_index(drop=True)
        positions = pd.Series(order)
        for source in sources:
            first, later = positions[positions == source].index
            key_value = df.at[later, spec.key]
            truth.append(InjectedError(int(later), spec.key, "duplicate", key_value, key_value))
            used.update({(int(first), spec.key), (int(later), spec.key)})

    def pick(columns: list[str]) -> tuple[int, str]:
        while True:
            cell = (int(rng.integers(0, len(df))), str(rng.choice(columns)))
            if cell not in used and df.at[cell[0], cell[1]] is not None:
                used.add(cell)
                return cell

    def corrupt(kind: str, columns: list[str], make) -> None:
        if kind not in kinds or not columns:
            return
        for _ in range(per_kind):
            row, column = pick(columns)
            original = df.at[row, column]
            df.at[row, column] = make(column, original)
            truth.append(InjectedError(row, column, kind, original, df.at[row, column]))

    corrupt("null", spec.required, lambda col, old: None)
    corrupt(
        "out_of_range", list(spec.ranges), lambda col, old: _out_of_range(*spec.ranges[col], rng)
    )
    corrupt("bad_date", list(spec.dates), lambda col, old: _bad_date(old, spec.dates[col], rng))
    corrupt(
        "invalid_category",
        list(spec.categories),
        lambda col, old: _bad_category(old, spec.categories[col], rng),
    )
    corrupt(
        "broken_fk",
        list(spec.foreign_keys),
        lambda col, old: _orphan_key(
            spec.references[spec.foreign_keys[col][0]][spec.foreign_keys[col][1]], rng
        ),
    )
    truth.sort(key=lambda e: (e.row, e.column))
    return Injection(df, truth)


def write_tables(spec: DatasetSpec, frame: pd.DataFrame, folder: Path) -> Path:
    """Write ``frame`` as ``<name>.csv`` plus the dataset's reference tables."""
    folder.mkdir(parents=True, exist_ok=True)
    csv = folder / f"{spec.name}.csv"
    frame.to_csv(csv, index=False)
    for name, reference in spec.references.items():
        reference.to_csv(folder / name, index=False)
    return csv


def write_truth(injection: Injection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(e) for e in injection.truth], indent=1), encoding="utf-8")


def write_case(spec: DatasetSpec, injection: Injection, case_dir: Path) -> Path:
    """Write one eval case and return the path of the dirty CSV.

    Layout: ``case_dir/data/`` holds the CSV and its reference tables and is the
    only folder the MCP server may read; ``case_dir/ground_truth.json`` sits
    outside it, so the agent cannot reach the labels through its tools.
    """
    csv = write_tables(spec, injection.frame, case_dir / "data")
    write_truth(injection, case_dir / "ground_truth.json")
    return csv
