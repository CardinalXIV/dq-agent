"""Agent loop against the real MCP server, with the model replaced by a script."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from conftest import ScriptedModel, call

from agent.config import AgentConfig
from agent.llm import ModelError
from agent.loop import _calls_from_content, run_agent

RULES = [
    {"type": "unique", "column": "order_id"},
    {"type": "in_range", "column": "quantity", "min": 1, "max": 100},
]
PROFILE = call("profile_dataset", path="orders.csv")
SAVE = call("save_report", path="orders.csv", findings=[{"rule": r, "note": "n"} for r in RULES])


def run(orders_csv: str, tmp_path: Path, replies: list[dict], **config):
    model = ScriptedModel(replies)
    trace = tmp_path / "trace.jsonl"
    result = asyncio.run(
        run_agent(
            orders_csv,
            model,
            AgentConfig(**config),
            trace_path=trace,
            report_dir=tmp_path / "reports",
        )
    )
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    return result, model, events


def tool_events(events: list[dict]) -> list[dict]:
    return [e for e in events if e["event"] == "tool_call"]


def test_happy_path_profiles_checks_and_saves_a_report(orders_csv, tmp_path):
    result, model, events = run(
        orders_csv,
        tmp_path,
        [PROFILE, call("run_check", path="orders.csv", rule=RULES[0]), SAVE],
    )
    assert result.stop_reason == "report_saved" and result.steps == 3
    assert (result.tool_calls, result.valid_tool_calls) == (3, 3)
    assert result.tool_call_validity == 1.0
    assert result.final_rules == RULES and result.checked_rules == [RULES[0]]
    assert Path(result.report_path) == tmp_path / "reports" / "orders_report.md"
    assert "| 2 | quantity |" in Path(result.report_path).read_text()

    # The model got the five MCP tools and saw each tool result on the next turn.
    assert len(model.tools) == 5
    last_turn = model.seen[-1]
    assert [m["role"] for m in last_turn] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert json.loads(last_turn[3]["content"])["rows"] == 6
    assert "'orders.csv'" in last_turn[1]["content"]


def test_trace_logs_every_call_and_result(orders_csv, tmp_path):
    result, _, events = run(orders_csv, tmp_path, [PROFILE, SAVE])
    assert [e["event"] for e in events] == [
        "run_start", "model_reply", "tool_call", "model_reply", "tool_call", "run_end"
    ]  # fmt: skip
    first = tool_events(events)[0]
    assert first["tool"] == "profile_dataset" and first["arguments"] == {"path": "orders.csv"}
    assert first["valid"] is True and json.loads(first["result"])["rows"] == 6
    assert events[0]["config"]["max_steps"] == 20
    assert events[-1]["stop_reason"] == "report_saved" and events[-1]["tool_calls"] == 2
    assert all("ts" in e for e in events)


def test_malformed_calls_are_fed_back_and_the_run_recovers(orders_csv, tmp_path):
    replies = [
        call("profile_data", path="orders.csv"),  # unknown tool
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "run_check", "arguments": "{not json"}}],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "run_check", "arguments": [1, 2]}}],
        },
        {"role": "assistant", "content": "", "tool_calls": ["garbage"]},
        call(
            "run_check", path="orders.csv", rule={"type": "in_range", "column": "qty", "min": 1}
        ),  # bad column
        call("run_check", path="orders.csv"),  # missing argument
        call("run_check", path="orders.csv", rule=RULES[1]),  # corrected
        SAVE,
    ]
    result, model, events = run(orders_csv, tmp_path, replies)
    assert result.stop_reason == "report_saved"
    assert (result.tool_calls, result.valid_tool_calls) == (8, 2)
    assert result.tool_call_validity == 0.25

    calls = tool_events(events)
    assert [c["valid"] for c in calls] == [False] * 6 + [True, True]
    assert [c["error_kind"] for c in calls[:6]] == ["malformed_call"] * 4 + ["tool_error"] * 2
    fed_back = [m["content"] for m in model.seen[-1] if m["role"] == "tool"]
    assert "unknown tool 'profile_data'; available tools:" in fed_back[0]
    assert "not valid JSON" in fed_back[1]
    assert "must be a JSON object, got list" in fed_back[2]
    assert "malformed tool call" in fed_back[3]
    assert "unknown column 'qty'; available columns:" in fed_back[4]
    assert "rule" in fed_back[5]


def test_step_cap_stops_the_loop_and_warns_on_the_last_turn(orders_csv, tmp_path):
    check = call("run_check", path="orders.csv", rule=RULES[0])
    result, model, _ = run(orders_csv, tmp_path, [PROFILE] + [check] * 10, max_steps=4)
    assert result.stop_reason == "max_steps" and result.steps == 4 and result.tool_calls == 4
    assert not result.report_saved and result.final_rules == []
    assert result.checked_rules == [RULES[0]]  # de-duplicated
    assert len(model.seen) == 4
    assert "last turn" in model.seen[-1][-1]["content"]
    assert "last turn" not in model.seen[-2][-1]["content"]


def test_plain_text_replies_get_nudged_then_the_run_gives_up(orders_csv, tmp_path):
    chatter = {"role": "assistant", "content": "The data looks fine to me."}
    result, model, _ = run(orders_csv, tmp_path, [PROFILE, chatter, chatter, chatter])
    assert result.stop_reason == "no_tool_call" and result.steps == 4
    assert "not saved a report yet" in model.seen[2][-1]["content"]

    recovered, _, _ = run(orders_csv, tmp_path, [chatter, PROFILE, SAVE])
    assert recovered.stop_reason == "report_saved"


def test_tool_call_written_as_json_text_is_recovered(orders_csv, tmp_path):
    as_text = {
        "role": "assistant",
        "content": '```json\n{"name": "profile_dataset", "parameters": {"path": "orders.csv"}}\n```',
    }
    result, model, events = run(orders_csv, tmp_path, [as_text, SAVE])
    assert result.stop_reason == "report_saved" and result.valid_tool_calls == 2
    assert events[1]["recovered_from_content"] is True
    follow_up = model.seen[1][-1]
    assert follow_up["role"] == "user" and follow_up["content"].startswith(
        "Result of profile_dataset:"
    )
    assert _calls_from_content("Let me call profile_dataset next.") == []
    assert _calls_from_content('{"answer": 42}') == []


def test_long_tool_results_are_truncated_for_the_model_but_not_in_the_trace(orders_csv, tmp_path):
    result, model, events = run(orders_csv, tmp_path, [PROFILE, SAVE], max_tool_result_chars=200)
    shown = model.seen[1][-1]["content"]
    assert shown.endswith("...[truncated]") and len(shown) < 250
    assert len(tool_events(events)[0]["result"]) > 1000


def test_model_backend_failure_ends_the_run_cleanly(orders_csv, tmp_path):
    class Broken:
        async def chat(self, messages, tools):
            raise ModelError("cannot reach Ollama")

    trace = tmp_path / "t.jsonl"
    result = asyncio.run(run_agent(orders_csv, Broken(), AgentConfig(), trace_path=trace))
    assert result.stop_reason == "model_error" and result.error == "cannot reach Ollama"
    assert json.loads(trace.read_text().splitlines()[-1])["event"] == "run_end"


def test_missing_dataset_raises_before_anything_starts(tmp_path):
    with pytest.raises(FileNotFoundError):
        asyncio.run(
            run_agent(
                tmp_path / "nope.csv", ScriptedModel([]), AgentConfig(), trace_path=tmp_path / "t"
            )
        )
