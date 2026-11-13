"""Validation rules: a small declarative schema plus deterministic evaluation.

A rule is a plain JSON object. The model proposes rules; this module validates
them and evaluates them with pandas. Nothing the model writes is ever executed
as code - the only "program" a rule can carry is a regular expression.

Semantics shared by every rule type:

* A cell is null when it is empty in the CSV.
* Only ``not_null`` fails on nulls. Every other rule skips null cells, so a
  missing value is reported once rather than by every rule on the column.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd

RULE_TYPES = (
    "not_null",
    "unique",
    "in_range",
    "in_set",
    "regex",
    "date_format",
    "foreign_key",
)

# Extra fields allowed per rule type (besides "type" and "column").
_FIELDS: dict[str, tuple[str, ...]] = {
    "not_null": (),
    "unique": (),
    "in_range": ("min", "max"),
    "in_set": ("values",),
    "regex": ("pattern",),
    "date_format": ("format",),
    "foreign_key": ("ref_path", "ref_column"),
}

MAX_PATTERN_LENGTH = 500

# JSON Schema for a rule. Documentation and a machine-readable contract for
# other MCP clients; `validate_rule` is the enforcement point and produces
# friendlier errors than a generic schema validator would.
RULE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["type", "column"],
    "properties": {
        "type": {"enum": list(RULE_TYPES)},
        "column": {"type": "string"},
        "min": {"type": "number"},
        "max": {"type": "number"},
        "values": {"type": "array", "minItems": 1},
        "pattern": {"type": "string", "maxLength": MAX_PATTERN_LENGTH},
        "format": {"type": "string"},
        "ref_path": {"type": "string"},
        "ref_column": {"type": "string"},
    },
    "additionalProperties": False,
}

RULE_HELP = """Rule JSON objects (exactly these fields):
  {"type": "not_null", "column": "id"}
  {"type": "unique", "column": "id"}
  {"type": "in_range", "column": "age", "min": 0, "max": 120}   (min or max may be omitted)
  {"type": "in_set", "column": "status", "values": ["open", "closed"]}   (case-sensitive)
  {"type": "regex", "column": "email", "pattern": "[^@]+@[^@]+"}   (must match the whole value)
  {"type": "date_format", "column": "created", "format": "%Y-%m-%d"}   (strftime, strict)
  {"type": "foreign_key", "column": "customer_id", "ref_path": "customers.csv", "ref_column": "customer_id"}
Null (empty) cells only fail not_null; every other rule skips them."""


class RuleError(ValueError):
    """A rule is malformed. The message is written for the model to act on."""


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value == value


def validate_rule(rule: Any, columns: list[str] | None = None) -> dict[str, Any]:
    """Return a normalised copy of ``rule`` or raise :class:`RuleError`.

    ``columns``, when given, is the dataset header; the rule's column must be in it.
    A JSON-encoded string is accepted because small models often stringify
    nested arguments.
    """
    if isinstance(rule, str):
        try:
            rule = json.loads(rule)
        except json.JSONDecodeError as exc:
            raise RuleError(
                f"rule must be a JSON object, got unparseable string: {exc.msg}"
            ) from exc
    if not isinstance(rule, dict):
        raise RuleError(f"rule must be a JSON object, got {type(rule).__name__}")

    rtype = rule.get("type")
    if not isinstance(rtype, str) or rtype.strip().lower() not in RULE_TYPES:
        raise RuleError(f"rule.type must be one of {list(RULE_TYPES)}, got {rtype!r}")
    rtype = rtype.strip().lower()

    column = rule.get("column")
    if not isinstance(column, str) or not column:
        raise RuleError('rule.column is required and must be a column name, e.g. "age"')
    if columns is not None and column not in columns:
        raise RuleError(f"unknown column {column!r}; available columns: {columns}")

    allowed = _FIELDS[rtype]
    extra = sorted(set(rule) - {"type", "column", *allowed})
    if extra:
        raise RuleError(
            f"unexpected field(s) {extra} for a {rtype} rule; "
            f"allowed fields: {['type', 'column', *allowed]}"
        )

    out: dict[str, Any] = {"type": rtype, "column": column}

    if rtype == "in_range":
        lo, hi = rule.get("min"), rule.get("max")
        if lo is None and hi is None:
            raise RuleError("in_range needs a numeric 'min', 'max', or both")
        for name, bound in (("min", lo), ("max", hi)):
            if bound is None:
                continue
            if not _is_number(bound):
                raise RuleError(f"in_range.{name} must be a number, got {bound!r}")
            out[name] = bound
        if lo is not None and hi is not None and lo > hi:
            raise RuleError(f"in_range.min ({lo}) must not be greater than max ({hi})")

    elif rtype == "in_set":
        values = rule.get("values")
        if not isinstance(values, list) or not values:
            raise RuleError("in_set.values must be a non-empty list of allowed values")
        if any(not isinstance(v, str | int | float | bool) for v in values):
            raise RuleError("in_set.values may only contain strings, numbers and booleans")
        out["values"] = list(values)

    elif rtype == "regex":
        pattern = rule.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise RuleError("regex.pattern is required and must be a non-empty string")
        if len(pattern) > MAX_PATTERN_LENGTH:
            raise RuleError(f"regex.pattern is longer than {MAX_PATTERN_LENGTH} characters")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise RuleError(f"regex.pattern does not compile: {exc}") from exc
        out["pattern"] = pattern

    elif rtype == "date_format":
        fmt = rule.get("format")
        if not isinstance(fmt, str) or "%" not in fmt:
            raise RuleError(
                f'date_format.format must be a strftime pattern such as "%Y-%m-%d", got {fmt!r}'
            )
        try:
            datetime.strptime(datetime(2024, 1, 2, 3, 4, 5).strftime(fmt), fmt)
        except ValueError as exc:
            raise RuleError(f"date_format.format {fmt!r} is not a valid strftime pattern") from exc
        out["format"] = fmt

    elif rtype == "foreign_key":
        for name in ("ref_path", "ref_column"):
            value = rule.get(name)
            if not isinstance(value, str) or not value:
                raise RuleError(f"foreign_key.{name} is required and must be a string")
            out[name] = value

    return out


_NUMERIC = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def canonical(value: Any) -> str:
    """Canonical text form used for set membership, so ``1``, ``"1"`` and ``"1.0"`` agree."""
    if isinstance(value, bool):
        return str(value).lower()
    text = str(value).strip()
    if _NUMERIC.match(text):
        number = float(text)
        return str(int(number)) if number.is_integer() else repr(number)
    return text


def matches_date_format(text: str, fmt: str) -> bool:
    """Strict check: the value must parse *and* round-trip to the same text.

    Plain ``strptime`` accepts ``2024-1-5`` for ``%Y-%m-%d``; the round trip rejects it.
    """
    try:
        return datetime.strptime(text, fmt).strftime(fmt) == text
    except ValueError:
        return False


def failing_mask(
    df: pd.DataFrame,
    rule: dict[str, Any],
    load_ref: Callable[[str], pd.DataFrame] | None = None,
) -> pd.Series:
    """Boolean Series, True where a row violates ``rule``.

    ``df`` must be loaded with every column as text (see ``tools.load_csv``) and
    ``rule`` must already be validated. ``load_ref`` resolves ``foreign_key.ref_path``.
    """
    col = df[rule["column"]]
    null = col.isna()
    rtype = rule["type"]

    if rtype == "not_null":
        return null

    if rtype == "unique":
        return col.duplicated(keep="first") & ~null

    if rtype == "in_range":
        number = pd.to_numeric(col, errors="coerce")
        bad = number.isna()  # non-numeric text in a numeric column is a violation
        if "min" in rule:
            bad |= number < rule["min"]
        if "max" in rule:
            bad |= number > rule["max"]
        return bad & ~null

    present = col[~null].astype(str)
    bad = pd.Series(False, index=df.index)

    if rtype == "in_set":
        allowed = {canonical(v) for v in rule["values"]}
        bad[present.index] = ~present.map(canonical).isin(allowed)
    elif rtype == "regex":
        pattern = re.compile(rule["pattern"])
        bad[present.index] = present.map(lambda s: pattern.fullmatch(s) is None)
    elif rtype == "date_format":
        fmt = rule["format"]
        bad[present.index] = present.map(lambda s: not matches_date_format(s.strip(), fmt))
    elif rtype == "foreign_key":
        if load_ref is None:
            raise RuleError("foreign_key rules need a reference loader")
        ref = load_ref(rule["ref_path"])
        if rule["ref_column"] not in ref.columns:
            raise RuleError(
                f"foreign_key.ref_column {rule['ref_column']!r} is not a column of "
                f"{rule['ref_path']!r}; available columns: {list(ref.columns)}"
            )
        allowed = set(ref[rule["ref_column"]].dropna().map(canonical))
        bad[present.index] = ~present.map(canonical).isin(allowed)
    else:  # pragma: no cover - validate_rule rejects unknown types
        raise RuleError(f"unsupported rule type {rtype!r}")
    return bad
