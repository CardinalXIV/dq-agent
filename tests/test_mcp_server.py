"""The real server over stdio, driven by the real MCP client. No model involved."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent.mcp_client import ToolServer


def with_server(data_dir: Path, scenario, report_dir: Path | None = None):
    async def main():
        async with ToolServer(root=data_dir, report_dir=report_dir) as server:
            return await scenario(server)

    return asyncio.run(main())


def test_server_lists_the_five_tools_with_schemas(data_dir):
    async def scenario(server):
        return server.tools

    tools = {t.name: t for t in with_server(data_dir, scenario)}
    assert set(tools) == {
        "profile_dataset",
        "sample_rows",
        "run_check",
        "get_failures",
        "save_report",
    }
    assert tools["run_check"].input_schema["required"] == ["path", "rule"]
    assert '"type": "foreign_key"' in tools["run_check"].description  # rule schema is advertised
    ollama = tools["sample_rows"].as_ollama_tool()
    assert ollama["type"] == "function" and ollama["function"]["name"] == "sample_rows"
    assert set(ollama["function"]["parameters"]["properties"]) == {"path", "n", "where"}


def test_tools_work_end_to_end_over_stdio(data_dir, tmp_path):
    rule = {"type": "unique", "column": "order_id"}

    async def scenario(server):
        return [
            await server.call("profile_dataset", {"path": "orders.csv"}),
            await server.call("sample_rows", {"path": "orders.csv", "n": 1}),
            await server.call("run_check", {"path": "orders.csv", "rule": rule}),
            await server.call("get_failures", {"path": "orders.csv", "rule": rule, "limit": 5}),
            await server.call("save_report", {"path": "orders.csv", "findings": [{"rule": rule}]}),
        ]

    results = with_server(data_dir, scenario, report_dir=tmp_path / "reports")
    assert not any(r.is_error for r in results)
    profile, sample, check, failures, report = (json.loads(r.text) for r in results)
    assert profile["rows"] == 6 and profile["related_files"][0]["path"] == "customers.csv"
    assert sample["rows"][0]["_row"] == 0
    assert check["failed"] == 1 and check["rule"] == rule
    assert failures["rows"][0]["_row"] == 5
    assert Path(report["report_path"]) == tmp_path / "reports" / "orders_report.md"
    assert Path(report["report_path"]).is_file()


def test_errors_come_back_as_error_results_not_crashes(data_dir, tmp_path):
    (tmp_path / "secret.csv").write_text("a\n1\n")

    async def scenario(server):
        return [
            await server.call(
                "run_check", {"path": "orders.csv", "rule": {"type": "bogus", "column": "x"}}
            ),
            await server.call("run_check", {"path": "orders.csv"}),  # missing argument
            await server.call("profile_dataset", {"path": "../secret.csv"}),
            await server.call("profile_dataset", {"path": "orders.csv"}),  # still alive afterwards
        ]

    bad_rule, missing_arg, escape, ok = with_server(data_dir, scenario)
    assert bad_rule.is_error and "rule.type must be one of" in bad_rule.text
    assert missing_arg.is_error and "rule" in missing_arg.text
    assert escape.is_error and "outside the allowed data directory" in escape.text
    assert not ok.is_error


def test_stringified_rule_argument_is_accepted(data_dir):
    async def scenario(server):
        return await server.call(
            "run_check",
            {"path": "orders.csv", "rule": '{"type": "not_null", "column": "customer_id"}'},
        )

    result = with_server(data_dir, scenario)
    assert not result.is_error and json.loads(result.text)["failed"] == 1
