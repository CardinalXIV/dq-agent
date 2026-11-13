from __future__ import annotations

import json
from collections import Counter

import pandas as pd
import pytest

from evals.datasets import DATASETS, DatasetSpec
from evals.inject import ERROR_TYPES, inject_errors, write_case
from server import tools
from server.rules import matches_date_format

SPECS = {name: build() for name, build in DATASETS.items()}


def oracle_rules(spec: DatasetSpec) -> list[dict]:
    """The rules someone who knows the clean-data contract would write."""
    rules = [{"type": "not_null", "column": c} for c in spec.required]
    rules.append({"type": "unique", "column": spec.key})
    rules += [
        {"type": "in_range", "column": c, "min": lo, "max": hi}
        for c, (lo, hi, _) in spec.ranges.items()
    ]
    rules += [{"type": "date_format", "column": c, "format": f} for c, f in spec.dates.items()]
    rules += [{"type": "in_set", "column": c, "values": v} for c, v in spec.categories.items()]
    rules += [
        {"type": "foreign_key", "column": c, "ref_path": ref, "ref_column": ref_col}
        for c, (ref, ref_col) in spec.foreign_keys.items()
    ]
    return rules


def flagged(csv, rules) -> set[tuple[int, str]]:
    return {(row, r["column"]) for r in rules for row in tools.failing_rows(str(csv), r)}


@pytest.mark.parametrize("name", list(SPECS))
def test_clean_datasets_satisfy_their_own_contract(name, tmp_path):
    spec = SPECS[name]
    csv = write_case(spec, inject_errors(spec, seed=0, kinds=()), tmp_path)
    assert flagged(csv, oracle_rules(spec)) == set()
    assert len(spec.frame) >= 300


def test_clean_datasets_are_deterministic():
    for name, build in DATASETS.items():
        pd.testing.assert_frame_equal(build().frame, SPECS[name].frame)


@pytest.mark.parametrize("name", list(SPECS))
def test_same_seed_same_output_different_seed_different_output(name):
    spec = SPECS[name]
    a, b, c = (inject_errors(spec, seed=s) for s in (7, 7, 8))
    pd.testing.assert_frame_equal(a.frame, b.frame)
    assert a.truth == b.truth
    assert a.truth != c.truth


def test_injection_does_not_mutate_the_clean_frame():
    spec = SPECS["orders"]
    before = spec.frame.copy()
    inject_errors(spec, seed=1)
    pd.testing.assert_frame_equal(spec.frame, before)


@pytest.mark.parametrize("name", list(SPECS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ground_truth_is_exactly_what_the_oracle_rules_flag(name, seed, tmp_path):
    """Every labelled cell is a real violation and nothing unlabelled is."""
    spec = SPECS[name]
    injection = inject_errors(spec, seed=seed)
    csv = write_case(spec, injection, tmp_path)
    truth_cells = {(e.row, e.column) for e in injection.truth}
    assert len(truth_cells) == len(injection.truth), "one error per cell"
    assert flagged(csv, oracle_rules(spec)) == truth_cells


@pytest.mark.parametrize("name", list(SPECS))
def test_every_applicable_error_type_is_injected_at_the_requested_rate(name):
    spec = SPECS[name]
    injection = inject_errors(spec, seed=3, rate=0.05)
    counts = Counter(e.error_type for e in injection.truth)
    expected = set(ERROR_TYPES) - (set() if spec.foreign_keys else {"broken_fk"})
    assert set(counts) == expected
    per_kind = round(0.05 * len(spec.frame))
    assert all(n == per_kind for n in counts.values())
    assert len(injection.frame) == len(spec.frame) + per_kind  # duplicates add rows


def test_each_error_type_has_the_intended_effect():
    spec = SPECS["orders"]
    injection = inject_errors(spec, seed=4)
    df = injection.frame
    reference = set(spec.references["customers.csv"]["customer_id"])
    for e in injection.truth:
        value = df.at[e.row, e.column]
        assert value == e.injected or (value is None and e.injected is None)
        if e.error_type == "null":
            assert value is None and e.original is not None
        elif e.error_type == "duplicate":
            assert e.column == spec.key
            assert (df[spec.key].iloc[: e.row] == value).sum() == 1  # an earlier copy exists
        elif e.error_type == "out_of_range":
            low, high, _ = spec.ranges[e.column]
            assert not low <= float(value) <= high
        elif e.error_type == "bad_date":
            assert not matches_date_format(value, spec.dates[e.column])
        elif e.error_type == "invalid_category":
            assert value not in spec.categories[e.column]
        elif e.error_type == "broken_fk":
            assert value not in reference


def test_kinds_filter_and_unknown_kind():
    spec = SPECS["customers"]
    only_nulls = inject_errors(spec, seed=0, kinds=("null",))
    assert {e.error_type for e in only_nulls.truth} == {"null"}
    assert len(only_nulls.frame) == len(spec.frame)
    with pytest.raises(ValueError, match="unknown error types"):
        inject_errors(spec, seed=0, kinds=("typo",))


def test_write_case_keeps_ground_truth_outside_the_data_folder(tmp_path):
    spec = SPECS["sensor_readings"]
    injection = inject_errors(spec, seed=0)
    csv = write_case(spec, injection, tmp_path)
    assert csv == tmp_path / "data" / "sensor_readings.csv"
    assert sorted(p.name for p in csv.parent.iterdir()) == ["devices.csv", "sensor_readings.csv"]
    truth = json.loads((tmp_path / "ground_truth.json").read_text())
    assert len(truth) == len(injection.truth)
    assert set(truth[0]) == {"row", "column", "error_type", "original", "injected"}
    # The CSV round-trips: what the tools read is what the injector labelled.
    loaded = tools.load_csv(csv)
    for e in injection.truth:
        cell = loaded.at[e.row, e.column]
        assert (pd.isna(cell) and e.injected is None) or cell == e.injected
