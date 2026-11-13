"""No-LLM baseline: derive rules mechanically from the profile.

This is what you get without any judgement about what a column *means*. It is
the bar the agent has to clear: if a 3B model cannot beat a page of
thresholds, the LLM is not earning its place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from server import tools

NOT_NULL_MAX_NULL_RATE = 0.10  # more nulls than this: assume the column is optional
UNIQUE_MIN_DISTINCT_RATIO = 0.95
IN_SET_MAX_DISTINCT = 20
IN_SET_MIN_SHARE = 0.01  # a value seen in <1% of rows is treated as invalid
FENCE_K = 3.0  # Tukey "far out" fences: [Q1 - 3*IQR, Q3 + 3*IQR]
DATE_MIN_MATCH = 0.8
FK_MIN_MATCH = 0.8


def _foreign_key(
    column: dict[str, Any], profile: dict[str, Any], csv: Path
) -> dict[str, Any] | None:
    """A same-named column that is a unique key in a sibling file is taken as a reference."""
    for related in profile["related_files"]:
        if column["name"] not in related["columns"]:
            continue
        ref_file = csv.parent / Path(related["path"]).name
        ref_profile = tools.profile_dataset(str(ref_file))
        ref_col = next(c for c in ref_profile["columns"] if c["name"] == column["name"])
        if ref_col["null_count"] or ref_col["distinct_count"] != ref_profile["rows"]:
            continue
        rule = {
            "type": "foreign_key",
            "column": column["name"],
            "ref_path": ref_file.name,
            "ref_column": column["name"],
        }
        check = tools.run_check(str(csv), rule)
        if check["failure_rate"] <= 1 - FK_MIN_MATCH:
            return rule
    return None


def baseline_rules(path: str | Path, top_k: int = IN_SET_MAX_DISTINCT) -> list[dict[str, Any]]:
    """Rules implied by the profile of ``path``."""
    csv = Path(path)
    profile = tools.profile_dataset(str(csv), top_k=top_k)
    rows = profile["rows"]
    rules: list[dict[str, Any]] = []

    for col in profile["columns"]:
        name, dtype = col["name"], col["dtype"]
        present = rows - col["null_count"]
        if not present:
            continue

        if col["null_rate"] <= NOT_NULL_MAX_NULL_RATE:
            rules.append({"type": "not_null", "column": name})

        distinct_ratio = col["distinct_count"] / present
        is_key = dtype in ("integer", "string") and distinct_ratio >= UNIQUE_MIN_DISTINCT_RATIO
        if is_key:
            rules.append({"type": "unique", "column": name})

        fk = None if is_key else _foreign_key(col, profile, csv)
        if fk:
            rules.append(fk)

        if dtype in ("integer", "float") and not is_key and not fk:
            q1, q3 = col["quantiles"]["p25"], col["quantiles"]["p75"]
            iqr = q3 - q1
            if iqr > 0:
                rules.append(
                    {
                        "type": "in_range",
                        "column": name,
                        "min": round(q1 - FENCE_K * iqr, 4),
                        "max": round(q3 + FENCE_K * iqr, 4),
                    }
                )

        if dtype == "date" and col["inferred_date_format"]["match_rate"] >= DATE_MIN_MATCH:
            rules.append(
                {
                    "type": "date_format",
                    "column": name,
                    "format": col["inferred_date_format"]["format"],
                }
            )

        all_values_visible = col["distinct_count"] <= len(col["top_values"])
        if dtype == "string" and not is_key and not fk and all_values_visible:
            common = [
                v["value"] for v in col["top_values"] if v["count"] / present >= IN_SET_MIN_SHARE
            ]
            if common and col["distinct_count"] <= IN_SET_MAX_DISTINCT:
                rules.append({"type": "in_set", "column": name, "values": common})

    return rules
