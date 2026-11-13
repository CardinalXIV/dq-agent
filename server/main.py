"""MCP server (stdio) exposing the data-quality tools.

Run with ``python -m server`` or the ``dq-agent-server`` script.

Environment:
  DQ_AGENT_ROOT        directory the tools may read from (default: current directory)
  DQ_AGENT_REPORT_DIR  where save_report writes (default: <dataset folder>/reports)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import tools
from .rules import RULE_HELP

# WARNING: keep per-request INFO lines off stderr, which the client shares with the user.
mcp = FastMCP("dq-agent", log_level="WARNING")


def _workspace() -> tools.Workspace:
    root = Path(os.environ.get("DQ_AGENT_ROOT") or Path.cwd()).expanduser().resolve()
    report_dir = os.environ.get("DQ_AGENT_REPORT_DIR")
    return tools.Workspace(root, Path(report_dir).expanduser().resolve() if report_dir else None)


def _dump(result: dict[str, Any]) -> str:
    # Compact JSON: tool results go straight into a small model's context window.
    return json.dumps(result, separators=(",", ":"), ensure_ascii=False)


@mcp.tool()
def profile_dataset(path: str) -> str:
    """Profile a CSV file: for every column the inferred dtype, null rate, distinct
    count, min/max and most frequent values (numeric columns also get quantiles,
    date columns the detected strftime format). Also lists other CSV files in the
    same folder, which are candidates for foreign_key rules. Call this first."""
    return _dump(tools.profile_dataset(path, ws=_workspace()))


@mcp.tool()
def sample_rows(path: str, n: int = 5, where: dict[str, Any] | None = None) -> str:
    """Return up to n rows (max 50) of a CSV, each with its zero-based "_row" number.
    Optional filter: where = {"column": "age", "op": "gt", "value": 100}.
    op is one of eq, ne, gt, ge, lt, le, contains, is_null, not_null."""
    return _dump(tools.sample_rows(path, n, where, ws=_workspace()))


RUN_CHECK_DOC = (
    "Run one validation rule against a CSV and return pass/fail counts. "
    "The rule is a JSON object; an invalid rule returns an error explaining the fix."
)
GET_FAILURES_DOC = (
    "Return the rows that violate a rule (up to limit, max 200), each with its zero-based "
    "'_row' number. Use it to see whether failures are real errors or whether the rule is "
    "wrong about the data."
)
SAVE_REPORT_DOC = (
    "Write the final Markdown report for a CSV. findings is a list of "
    '{"rule": {...}, "note": "short comment"} objects, one per rule to include. '
    "Every rule is re-run by the server, so do not put counts in the note."
)


# The rule schema is part of the contract of every tool that takes a rule.
@mcp.tool(description=f"{RUN_CHECK_DOC}\n\n{RULE_HELP}")
def run_check(path: str, rule: dict[str, Any]) -> str:
    return _dump(tools.run_check(path, rule, ws=_workspace()))


@mcp.tool(description=f"{GET_FAILURES_DOC}\n\n{RULE_HELP}")
def get_failures(path: str, rule: dict[str, Any], limit: int = 20) -> str:
    return _dump(tools.get_failures(path, rule, limit, ws=_workspace()))


@mcp.tool(description=f"{SAVE_REPORT_DOC}\n\n{RULE_HELP}")
def save_report(path: str, findings: list[dict[str, Any]]) -> str:
    return _dump(tools.save_report(path, findings, ws=_workspace()))


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
