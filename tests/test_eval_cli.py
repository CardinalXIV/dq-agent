from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from conftest import ScriptedModel, call

from agent import cli
from agent.config import AgentConfig
from agent.llm import ModelError, OllamaChat, list_local_models, model_is_available
from evals.run_eval import BASELINE, run_eval

DEAD_HOST = "http://127.0.0.1:9"  # nothing listens on the discard port


def scripted_factory(config: AgentConfig) -> ScriptedModel:
    """A "model" that knows the customers schema: enough to exercise the scoring path."""
    path = "customers.csv"
    rules = [
        {"type": "not_null", "column": "age"},
        {"type": "unique", "column": "customer_id"},
        {"type": "in_set", "column": "plan", "values": ["free", "basic", "pro", "enterprise"]},
    ]
    return ScriptedModel(
        [
            call("profile_dataset", path=path),
            call("run_check", path=path, rule={"type": "nope", "column": "age"}),
            call("save_report", path=path, findings=[{"rule": r} for r in rules]),
        ]
    )


def test_eval_scores_agent_and_baseline_and_writes_results(tmp_path):
    runs = asyncio.run(
        run_eval(
            ["fake-model"],
            seeds=[0, 1],
            out_dir=tmp_path / "results",
            work_dir=tmp_path / "work",
            config=AgentConfig(),
            datasets=["customers"],
            model_factory=scripted_factory,
            log=lambda _: None,
        )
    )
    assert [(r.system, r.seed, r.status) for r in runs] == [
        (BASELINE, 0, "ok"), ("fake-model", 0, "ok"), (BASELINE, 1, "ok"), ("fake-model", 1, "ok")
    ]  # fmt: skip
    agent = runs[1]
    assert (agent.steps, agent.tool_calls, agent.valid_tool_calls, agent.report_saved) == (
        3,
        3,
        2,
        True,
    )
    # The scripted rules are exact for three error types and blind to the rest.
    assert agent.score.overall.fp == 0
    assert agent.score.by_type["duplicate"].recall == 1.0
    assert agent.score.by_type["invalid_category"].recall == pytest.approx(5 / 9, abs=0.45)
    assert agent.score.by_type["bad_date"].recall == 0.0
    assert Path(agent.trace_path).is_file()
    assert (tmp_path / "work/customers/seed0/reports/fake-model/customers_report.md").is_file()

    text = (tmp_path / "results" / "results.md").read_text()
    assert "| baseline (no LLM) | 2/2 |" in text
    assert (
        "| fake-model | 2/2 | 1.00 |" in text and "| 0.67 | 3.0 |" in text and "| 2/2 |\n" in text
    )
    assert "## Precision / recall by error type" in text and "## By dataset" in text
    raw = json.loads((tmp_path / "results" / "results.json").read_text())
    assert len(raw["runs"]) == 4 and raw["meta"]["seeds"] == [0, 1]


def test_eval_without_ollama_reports_models_as_skipped_not_scored(tmp_path):
    runs = asyncio.run(
        run_eval(
            ["llama3.2:3b"],
            seeds=[0],
            out_dir=tmp_path / "results",
            work_dir=tmp_path / "work",
            config=AgentConfig(ollama_host=DEAD_HOST),
            datasets=["orders"],
            log=lambda _: None,
        )
    )
    skipped = [r for r in runs if r.system == "llama3.2:3b"]
    assert [r.status for r in skipped] == ["skipped"] and "not reachable" in skipped[0].detail
    text = (tmp_path / "results" / "results.md").read_text()
    assert "| llama3.2:3b | 0/1 | - | - | - | - | - | - | 0/0 |" in text
    assert "## Skipped and failed runs" in text


def test_eval_rejects_unknown_dataset(tmp_path):
    with pytest.raises(ValueError, match="unknown datasets"):
        asyncio.run(
            run_eval(
                [],
                seeds=[0],
                out_dir=tmp_path,
                work_dir=tmp_path,
                config=AgentConfig(),
                datasets=["x"],
            )
        )


def test_cli_eval_baseline_only(tmp_path, capsys):
    code = cli.main(
        [
            "eval",
            "--seeds",
            "0",
            "--datasets",
            "sensor_readings",
            "--out",
            str(tmp_path / "r"),
            "--work-dir",
            str(tmp_path / "w"),
        ]  # fmt: skip
    )
    assert code == 0
    assert (tmp_path / "r" / "results.md").is_file()
    assert "sensor_readings seed=0 baseline" in capsys.readouterr().out


def test_cli_eval_never_overwrites_earlier_results(tmp_path, capsys):
    out = tmp_path / "r"
    out.mkdir()
    (out / "results.md").write_text("earlier run")
    args = ["eval", "--seeds", "0", "--datasets", "sensor_readings", "--out", str(out)]
    assert cli.main(args) == 2
    assert "already holds eval results" in capsys.readouterr().err
    assert (out / "results.md").read_text() == "earlier run"
    assert not (out / "work").exists()  # refused before any case was written


def test_cli_eval_defaults_to_a_dated_folder_with_its_own_work_dir(tmp_path, monkeypatch):
    from datetime import datetime

    stamp = datetime(2026, 12, 23, 9, 5)
    assert cli.default_eval_dir(now=stamp) == Path("results/2026-12-23_0905")
    assert cli.default_eval_dir("clearer errors/v2", now=stamp) == Path(
        "results/2026-12-23_0905-clearer-errors-v2"
    )
    monkeypatch.chdir(tmp_path)
    assert cli.main(["eval", "--seeds", "0", "--datasets", "sensor_readings", "--label", "t"]) == 0
    (run_dir,) = (tmp_path / "results").iterdir()
    assert run_dir.name.endswith("-t")
    assert (run_dir / "results.md").is_file() and (run_dir / "results.json").is_file()
    assert (run_dir / "work" / "sensor_readings" / "seed0").is_dir()


def test_cli_generate_and_baseline_run(tmp_path, capsys):
    assert cli.main(["generate", "--out", str(tmp_path / "data")]) == 0
    csv = tmp_path / "data" / "dirty" / "orders" / "orders.csv"
    assert csv.is_file() and (tmp_path / "data" / "clean" / "customers" / "customers.csv").is_file()
    assert cli.main(["run", str(csv), "--baseline", "--report-dir", str(tmp_path / "rep")]) == 0
    assert (tmp_path / "rep" / "orders_report.md").is_file()
    assert "baseline:" in capsys.readouterr().out


def test_cli_run_reports_unreachable_ollama(orders_csv, tmp_path, capsys):
    code = cli.main(
        [
            "run",
            orders_csv,
            "--host",
            DEAD_HOST,
            "--trace",
            str(tmp_path / "t.jsonl"),
            "--report-dir",
            str(tmp_path / "rep"),
        ]  # fmt: skip
    )
    captured = capsys.readouterr()
    assert (
        code == 1
        and "cannot reach Ollama" in captured.err
        and "stopped: model_error" in captured.out
    )


def test_cli_run_missing_file(tmp_path, capsys):
    assert cli.main(["run", str(tmp_path / "nope.csv")]) == 2


# --- Ollama client (HTTP mocked) and config -------------------------------


def ollama_with(handler) -> OllamaChat:
    return OllamaChat(AgentConfig(model="m1", num_ctx=4096), transport=httpx.MockTransport(handler))


def test_ollama_client_sends_tools_and_returns_the_message():
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content), url=str(request.url))
        return httpx.Response(200, json={"message": call("profile_dataset", path="a.csv")})

    client = ollama_with(handler)
    reply = asyncio.run(client.chat([{"role": "user", "content": "hi"}], [{"type": "function"}]))
    assert reply["tool_calls"][0]["function"]["arguments"] == {"path": "a.csv"}
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert (
        sent["model"] == "m1"
        and sent["stream"] is False
        and sent["tools"] == [{"type": "function"}]
    )
    assert sent["options"] == {"temperature": 0.0, "seed": 0, "num_ctx": 4096}


def test_ollama_client_turns_http_errors_into_model_errors():
    client = ollama_with(lambda r: httpx.Response(404, json={"error": "model 'm1' not found"}))
    with pytest.raises(ModelError, match=r"HTTP 404: model 'm1' not found - try `ollama pull m1`"):
        asyncio.run(client.chat([], []))
    client = ollama_with(lambda r: httpx.Response(200, json={"done": True}))
    with pytest.raises(ModelError, match="without a message"):
        asyncio.run(client.chat([], []))


def test_ollama_unreachable():
    assert asyncio.run(list_local_models(DEAD_HOST)) is None
    with pytest.raises(ModelError, match="cannot reach Ollama"):
        asyncio.run(OllamaChat(AgentConfig(ollama_host=DEAD_HOST)).chat([], []))


def test_model_is_available():
    local = ["llama3.2:3b", "qwen3:latest"]
    assert model_is_available("llama3.2:3b", local) and model_is_available("qwen3", local)
    assert not model_is_available("llama3.2", local)


def test_config_precedence(monkeypatch):
    monkeypatch.setenv("DQ_AGENT_MODEL", "from-env")
    monkeypatch.setenv("DQ_AGENT_MAX_STEPS", "7")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    config = AgentConfig.from_env(model=None, max_steps=9)
    assert (config.model, config.max_steps) == ("from-env", 9)
    assert config.ollama_host == "http://127.0.0.1:11434"
    with pytest.raises(ValueError):
        AgentConfig.from_env(max_steps=0)
