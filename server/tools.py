"""The five data-quality tools as plain functions.

`server.main` wraps these for MCP; the eval harness and the baseline call them
directly. Everything here is deterministic pandas code.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .rules import RuleError, canonical, failing_mask, matches_date_format, validate_rule

# Formats tried when guessing whether a text column holds dates.
DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%Y%m%d",
)
DATE_SNIFF_SAMPLE = 2000
DATE_MATCH_THRESHOLD = 0.8
NUMERIC_THRESHOLD = 0.95
MAX_SAMPLE_ROWS = 50
MAX_FAILURE_ROWS = 200
WHERE_OPS = ("eq", "ne", "gt", "ge", "lt", "le", "contains", "is_null", "not_null")


class ToolError(ValueError):
    """A tool call cannot be carried out. The message is written for the model."""


@dataclass(frozen=True)
class Workspace:
    """Where tools may read and write.

    ``root=None`` means unrestricted (direct library use). The MCP server always
    sets a root so a model cannot read arbitrary files on the machine.
    """

    root: Path | None = None
    report_dir: Path | None = None

    def resolve(self, path: str, relative_to: Path | None = None) -> Path:
        if not isinstance(path, str) or not path.strip():
            raise ToolError("path must be a non-empty string")
        candidate = Path(path.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = (relative_to or self.root or Path.cwd()) / candidate
        candidate = candidate.resolve()
        if self.root is not None and not candidate.is_relative_to(self.root.resolve()):
            raise ToolError(f"path {path!r} is outside the allowed data directory")
        return candidate

    def display(self, path: Path) -> str:
        """Path as shown to the model: relative to the root when there is one."""
        if self.root is not None:
            try:
                return str(path.relative_to(self.root.resolve()))
            except ValueError:
                pass
        return str(path)


UNRESTRICTED = Workspace()


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV with every column as text; only empty cells are null.

    Keeping text avoids pandas silently turning ``007`` into ``7`` or an integer
    column with one blank into floats, and lets each rule decide how to parse.
    """
    if not path.is_file():
        raise ToolError(f"file not found: {path.name}")
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    except Exception as exc:  # pandas raises several unrelated types here
        raise ToolError(f"could not parse {path.name} as CSV: {exc}") from exc


def _number(value: float) -> int | float:
    value = float(value)
    return int(value) if value.is_integer() else float(f"{value:.6g}")


def _sniff_date_format(values: pd.Series) -> tuple[str, float] | None:
    sample = values.head(DATE_SNIFF_SAMPLE)
    best: tuple[str, float] | None = None
    for fmt in DATE_FORMATS:
        rate = float(sample.map(lambda s, fmt=fmt: matches_date_format(s.strip(), fmt)).mean())
        if best is None or rate > best[1]:
            best = (fmt, rate)
    return best if best and best[1] >= DATE_MATCH_THRESHOLD else None


def _profile_column(name: str, col: pd.Series, top_k: int) -> dict[str, Any]:
    total = len(col)
    present = col.dropna().astype(str)
    info: dict[str, Any] = {
        "name": name,
        "dtype": "empty",
        "null_count": int(total - len(present)),
        "null_rate": round((total - len(present)) / total, 4) if total else 0.0,
        "distinct_count": int(present.nunique()),
        "min": None,
        "max": None,
        "top_values": [
            {"value": value, "count": int(count)}
            for value, count in present.value_counts().head(top_k).items()
        ],
    }
    if present.empty:
        return info

    numeric = pd.to_numeric(present, errors="coerce")
    numeric_rate = float(numeric.notna().mean())
    if numeric_rate >= NUMERIC_THRESHOLD:
        values = numeric.dropna()
        info["dtype"] = "integer" if (values % 1 == 0).all() else "float"
        info["min"], info["max"] = _number(values.min()), _number(values.max())
        info["mean"] = _number(values.mean())
        info["quantiles"] = {
            f"p{int(q * 100):02d}": _number(values.quantile(q))
            for q in (0.01, 0.25, 0.5, 0.75, 0.99)
        }
        if numeric_rate < 1:
            info["non_numeric_count"] = int(numeric.isna().sum())
        return info

    sniffed = _sniff_date_format(present)
    if sniffed:
        fmt, rate = sniffed
        info["dtype"] = "date"
        info["inferred_date_format"] = {"format": fmt, "match_rate": round(rate, 4)}
        parsed = [
            datetime.strptime(s.strip(), fmt)
            for s in present
            if matches_date_format(s.strip(), fmt)
        ]
        info["min"], info["max"] = min(parsed).strftime(fmt), max(parsed).strftime(fmt)
        return info

    info["dtype"] = "string"
    info["min"], info["max"] = present.min(), present.max()
    lengths = present.str.len()
    info["min_length"], info["max_length"] = int(lengths.min()), int(lengths.max())
    return info


def profile_dataset(path: str, top_k: int = 10, ws: Workspace = UNRESTRICTED) -> dict[str, Any]:
    """Per-column dtype, null rate, distinct count, min/max and top values."""
    file = ws.resolve(path)
    df = load_csv(file)
    related = []
    for other in sorted(file.parent.glob("*.csv"))[:20]:
        if other == file:
            continue
        try:
            header = list(pd.read_csv(other, nrows=0).columns)
        except Exception:
            continue
        related.append({"path": ws.display(other), "columns": header})
    return {
        "path": ws.display(file),
        "rows": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": [_profile_column(name, df[name], top_k) for name in df.columns],
        # Other CSVs in the same folder: candidates for foreign_key rules.
        "related_files": related,
    }


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for index, row in df.iterrows():
        record: dict[str, Any] = {"_row": int(index)}
        record.update({k: (None if pd.isna(v) else v) for k, v in row.items()})
        rows.append(record)
    return rows


def _where_mask(df: pd.DataFrame, where: Any) -> pd.Series:
    if not isinstance(where, dict):
        raise ToolError('where must be an object like {"column": "age", "op": "gt", "value": 100}')
    column, op = where.get("column"), where.get("op", "eq")
    if column not in df.columns:
        raise ToolError(
            f"where.column {column!r} is unknown; available columns: {list(df.columns)}"
        )
    if op not in WHERE_OPS:
        raise ToolError(f"where.op must be one of {list(WHERE_OPS)}, got {op!r}")
    col = df[column]
    if op == "is_null":
        return col.isna()
    if op == "not_null":
        return col.notna()
    if "value" not in where:
        raise ToolError(f"where.value is required for op {op!r}")
    value = where["value"]
    if op in ("eq", "ne"):
        equal = col.notna() & (col.astype(str).map(canonical) == canonical(value))
        return equal if op == "eq" else col.notna() & ~equal
    if op == "contains":
        return col.notna() & col.astype(str).str.contains(str(value), regex=False)
    try:
        bound = float(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"where.value must be a number for op {op!r}, got {value!r}") from exc
    number = pd.to_numeric(col, errors="coerce")
    return {
        "gt": number > bound,
        "ge": number >= bound,
        "lt": number < bound,
        "le": number <= bound,
    }[op]


def sample_rows(
    path: str, n: int = 5, where: dict[str, Any] | None = None, ws: Workspace = UNRESTRICTED
) -> dict[str, Any]:
    """First ``n`` rows, optionally filtered by one structured condition."""
    df = load_csv(ws.resolve(path))
    if isinstance(n, bool) or not isinstance(n, int):
        raise ToolError(f"n must be an integer, got {n!r}")
    n = max(1, min(n, MAX_SAMPLE_ROWS))
    matched = df[_where_mask(df, where)] if where else df
    return {
        "total_rows": int(len(df)),
        "matched": int(len(matched)),
        "rows": _records(matched.head(n)),
    }


def _evaluate(
    path: str, rule: Any, ws: Workspace
) -> tuple[pd.DataFrame, dict[str, Any], pd.Series]:
    file = ws.resolve(path)
    df = load_csv(file)
    try:
        checked = validate_rule(rule, list(df.columns))
        mask = failing_mask(
            df, checked, load_ref=lambda ref: load_csv(ws.resolve(ref, relative_to=file.parent))
        )
    except RuleError as exc:
        raise ToolError(f"invalid rule: {exc}") from exc
    return df, checked, mask


def _summary(df: pd.DataFrame, rule: dict[str, Any], mask: pd.Series) -> dict[str, Any]:
    nulls = int(df[rule["column"]].isna().sum())
    checked = len(df) if rule["type"] == "not_null" else len(df) - nulls
    failed = int(mask.sum())
    return {
        "rule": rule,
        "status": "fail" if failed else "pass",
        "total_rows": int(len(df)),
        "null_count": nulls,
        "checked": int(checked),
        "passed": int(checked - failed),
        "failed": failed,
        "failure_rate": round(failed / checked, 4) if checked else 0.0,
    }


def run_check(path: str, rule: Any, ws: Workspace = UNRESTRICTED) -> dict[str, Any]:
    """Run one rule and return pass/fail counts."""
    df, checked, mask = _evaluate(path, rule, ws)
    return _summary(df, checked, mask)


def failing_rows(path: str, rule: Any, ws: Workspace = UNRESTRICTED) -> list[int]:
    """Zero-based row numbers that violate ``rule`` (used by the eval harness)."""
    _, _, mask = _evaluate(path, rule, ws)
    return [int(i) for i in mask[mask].index]


def get_failures(
    path: str, rule: Any, limit: int = 20, ws: Workspace = UNRESTRICTED
) -> dict[str, Any]:
    """Return the rows that violate ``rule``, up to ``limit``."""
    df, checked, mask = _evaluate(path, rule, ws)
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ToolError(f"limit must be an integer, got {limit!r}")
    limit = max(1, min(limit, MAX_FAILURE_ROWS))
    failures = df[mask]
    return {
        "rule": checked,
        "failed": int(len(failures)),
        "returned": int(min(limit, len(failures))),
        "rows": _records(failures.head(limit)),
    }


def _describe(rule: dict[str, Any]) -> str:
    extras = ", ".join(f"{k}={rule[k]!r}" for k in rule if k not in ("type", "column"))
    return f"{rule['type']}({extras})" if extras else rule["type"]


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def save_report(path: str, findings: Any, ws: Workspace = UNRESTRICTED) -> dict[str, Any]:
    """Write a Markdown report.

    ``findings`` is a list of ``{"rule": {...}, "note": "optional comment"}``
    (a bare rule object is accepted too). Every rule is re-run here, so all
    numbers in the report come from pandas, never from the model.
    """
    import json

    if isinstance(findings, str):
        try:
            findings = json.loads(findings)
        except json.JSONDecodeError as exc:
            raise ToolError("findings must be a list of {rule, note} objects") from exc
    if not isinstance(findings, list) or not findings:
        raise ToolError(
            'findings must be a non-empty list of {"rule": {...}, "note": "..."} objects; '
            "include every rule you want in the report, passing ones too"
        )

    file = ws.resolve(path)
    results = []
    for index, finding in enumerate(findings):
        if isinstance(finding, dict) and "rule" in finding:
            rule, note = finding["rule"], finding.get("note")
        else:
            rule, note = finding, None
        try:
            df, checked, mask = _evaluate(path, rule, ws)
        except ToolError as exc:
            raise ToolError(f"findings[{index}]: {exc}") from exc
        summary = _summary(df, checked, mask)
        summary["note"] = str(note) if note else ""
        summary["examples"] = [
            (int(i), None if pd.isna(v) else v)
            for i, v in df.loc[mask, checked["column"]].head(5).items()
        ]
        results.append(summary)

    failed = [r for r in results if r["failed"]]
    lines = [
        f"# Data quality report: {file.name}",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Rows: {len(df)}, columns: {df.shape[1]}",
        f"- Rules checked: {len(results)}, failing: {len(failed)}",
        "",
        "## Summary",
        "",
        "| # | Column | Rule | Checked | Failed | Failure rate | Status |",
        "|---|--------|------|---------|--------|--------------|--------|",
    ]
    for n, r in enumerate(results, 1):
        lines.append(
            f"| {n} | {_cell(r['rule']['column'])} | {_cell(_describe(r['rule']))} | {r['checked']} "
            f"| {r['failed']} | {r['failure_rate']:.2%} | {r['status'].upper()} |"
        )
    lines += ["", "## Failing rules", ""]
    if not failed:
        lines.append("No rule failed.")
    for r in failed:
        lines.append(f"### `{r['rule']['column']}`: {_describe(r['rule'])}")
        lines.append("")
        lines.append(
            f"{r['failed']} of {r['checked']} checked rows failed ({r['failure_rate']:.2%})."
        )
        if r["note"]:
            lines.append(f"\nNote: {r['note']}")
        lines.append("\nExamples (zero-based row number, value):\n")
        lines += [f"- row {row}: `{value!r}`" for row, value in r["examples"]]
        lines.append("")
    lines += [
        "## Rules (JSON)",
        "",
        "```json",
        json.dumps([r["rule"] for r in results], indent=2),
        "```",
        "",
    ]

    out_dir = ws.report_dir or file.parent / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / f"{file.stem}_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return {
        "report_path": str(report),
        "rules": [r["rule"] for r in results],
        "rules_checked": len(results),
        "rules_failing": len(failed),
        "failed_rows_total": sum(r["failed"] for r in results),
    }
