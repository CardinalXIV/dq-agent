from __future__ import annotations

import pandas as pd
import pytest

from server.rules import (
    RULE_TYPES,
    RuleError,
    canonical,
    failing_mask,
    matches_date_format,
    validate_rule,
)


def frame(**columns: list) -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in columns.items()})


def failing(df: pd.DataFrame, rule: dict, **kwargs) -> list[int]:
    mask = failing_mask(df, validate_rule(rule, list(df.columns)), **kwargs)
    return [int(i) for i in mask[mask].index]


# --- validation -----------------------------------------------------------


@pytest.mark.parametrize(
    "rule",
    [
        {"type": "not_null", "column": "a"},
        {"type": "unique", "column": "a"},
        {"type": "in_range", "column": "a", "min": 0},
        {"type": "in_range", "column": "a", "min": 0, "max": 1.5},
        {"type": "in_set", "column": "a", "values": ["x", 1]},
        {"type": "regex", "column": "a", "pattern": r"\d+"},
        {"type": "date_format", "column": "a", "format": "%Y-%m-%d"},
        {"type": "foreign_key", "column": "a", "ref_path": "r.csv", "ref_column": "id"},
    ],
)
def test_valid_rules_round_trip(rule):
    assert validate_rule(rule, ["a"]) == rule


def test_every_rule_type_is_covered_by_the_valid_cases():
    assert set(RULE_TYPES) == {
        "not_null", "unique", "in_range", "in_set", "regex", "date_format", "foreign_key"
    }  # fmt: skip


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ("not json", "JSON object"),
        (["not_null", "a"], "JSON object"),
        ({"column": "a"}, "rule.type must be one of"),
        ({"type": "is_positive", "column": "a"}, "rule.type must be one of"),
        ({"type": "not_null"}, "rule.column is required"),
        ({"type": "not_null", "column": "zzz"}, "available columns: ['a']"),
        ({"type": "not_null", "column": "a", "min": 1}, "unexpected field(s) ['min']"),
        ({"type": "in_range", "column": "a"}, "needs a numeric"),
        ({"type": "in_range", "column": "a", "min": "0"}, "must be a number"),
        ({"type": "in_range", "column": "a", "min": True}, "must be a number"),
        ({"type": "in_range", "column": "a", "min": 5, "max": 1}, "must not be greater"),
        ({"type": "in_set", "column": "a", "values": []}, "non-empty list"),
        ({"type": "in_set", "column": "a", "values": "x"}, "non-empty list"),
        ({"type": "in_set", "column": "a", "values": [{"x": 1}]}, "strings, numbers"),
        ({"type": "regex", "column": "a", "pattern": "("}, "does not compile"),
        ({"type": "regex", "column": "a", "pattern": "a" * 501}, "longer than"),
        ({"type": "date_format", "column": "a", "format": "YYYY-MM-DD"}, "strftime pattern"),
        ({"type": "foreign_key", "column": "a", "ref_path": "r.csv"}, "ref_column is required"),
    ],
)
def test_invalid_rules_are_rejected_with_an_actionable_message(rule, message):
    with pytest.raises(RuleError) as excinfo:
        validate_rule(rule, ["a"])
    assert message in str(excinfo.value)


def test_json_string_rule_and_type_case_are_normalised():
    assert validate_rule('{"type": " Not_Null ", "column": "a"}') == {
        "type": "not_null",
        "column": "a",
    }


# --- evaluation -----------------------------------------------------------


def test_not_null():
    assert failing(frame(a=["x", None, "y", None]), {"type": "not_null", "column": "a"}) == [1, 3]


def test_unique_flags_later_occurrences_and_skips_nulls():
    df = frame(a=["x", "y", "x", None, None, "x"])
    assert failing(df, {"type": "unique", "column": "a"}) == [2, 5]


def test_in_range_bounds_are_inclusive_and_text_fails():
    df = frame(a=["0", "10", "-1", "10.01", "abc", None])
    assert failing(df, {"type": "in_range", "column": "a", "min": 0, "max": 10}) == [2, 3, 4]
    assert failing(df, {"type": "in_range", "column": "a", "max": 10}) == [3, 4]


def test_in_set_is_case_sensitive_and_number_tolerant():
    df = frame(a=["open", "Open", "closed", None, "1", "1.0", "2"])
    assert failing(df, {"type": "in_set", "column": "a", "values": ["open", "closed", 1]}) == [1, 6]


def test_regex_must_match_whole_value():
    df = frame(a=["AB12", "AB123", "xAB12", None])
    assert failing(df, {"type": "regex", "column": "a", "pattern": r"[A-Z]{2}\d{2}"}) == [1, 2]


def test_date_format_is_strict():
    df = frame(a=["2024-01-05", "2024-1-5", "05/01/2024", "2024-02-30", None])
    assert failing(df, {"type": "date_format", "column": "a", "format": "%Y-%m-%d"}) == [1, 2, 3]


def test_foreign_key():
    df = frame(a=["C1", "C9", None, "C2"])
    ref = frame(id=["C1", "C2", None])
    rule = {"type": "foreign_key", "column": "a", "ref_path": "r.csv", "ref_column": "id"}
    assert failing(df, rule, load_ref=lambda path: ref) == [1]


def test_foreign_key_unknown_ref_column():
    rule = {"type": "foreign_key", "column": "a", "ref_path": "r.csv", "ref_column": "nope"}
    with pytest.raises(RuleError, match="available columns"):
        failing(frame(a=["C1"]), rule, load_ref=lambda path: frame(id=["C1"]))


def test_helpers():
    assert canonical(1) == canonical("1") == canonical("1.0") == "1"
    assert canonical(" x ") == "x"
    assert canonical("nan") == "nan"  # text, not a float
    assert matches_date_format("2024-01-05", "%Y-%m-%d")
    assert not matches_date_format("2024-13-05", "%Y-%m-%d")
