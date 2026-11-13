"""The agent loop: model turn -> tool calls -> results back to the model.

The model only chooses tools and arguments. Malformed calls (unknown tool,
arguments that are not an object, arguments the server rejects) never raise:
the error text goes back to the model as the tool result so it can correct
itself. Everything is appended to a JSONL trace.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .llm import ChatModel, ModelError
from .mcp_client import ToolServer
from .prompts import LAST_STEP, NUDGE, SYSTEM_PROMPT, user_prompt

REPORT_TOOL = "save_report"
CHECK_TOOL = "run_check"


@dataclass
class AgentResult:
    dataset: str
    model: str
    stop_reason: str  # report_saved | max_steps | no_tool_call | model_error
    steps: int = 0
    tool_calls: int = 0
    valid_tool_calls: int = 0
    wall_time_s: float = 0.0
    report_path: str | None = None
    # Rules in the saved report, as normalised by the server.
    final_rules: list[dict[str, Any]] = field(default_factory=list)
    # Every rule a successful run_check executed (fallback when no report was saved).
    checked_rules: list[dict[str, Any]] = field(default_factory=list)
    trace_path: str | None = None
    error: str | None = None

    @property
    def report_saved(self) -> bool:
        return self.report_path is not None

    @property
    def tool_call_validity(self) -> float | None:
        return self.valid_tool_calls / self.tool_calls if self.tool_calls else None


class Trace:
    """Append-only JSONL log of one run."""

    def __init__(
        self, path: Path, on_event: Callable[[dict[str, Any]], None] | None = None
    ) -> None:
        self.path = path
        self._on_event = on_event
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8")

    def write(self, event: str, **data: Any) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "event": event,
        }
        record.update(data)
        self._file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._file.flush()
        if self._on_event:
            self._on_event(record)

    def close(self) -> None:
        self._file.close()


def _calls_from_content(content: str) -> list[dict[str, Any]]:
    """Recover tool calls that a model wrote as JSON text instead of a tool call.

    Small models do this regularly. Only a reply that is *entirely* one JSON
    object (or list of objects) with a "name" key is accepted.
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    calls = []
    for item in data if isinstance(data, list) else [data]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return []
        arguments = item.get("arguments", item.get("parameters", {}))
        calls.append({"function": {"name": item["name"], "arguments": arguments}})
    return calls


def _parse_call(call: Any, known: set[str]) -> tuple[str, dict[str, Any] | None, str | None]:
    """Return (name, arguments, error). ``error`` is set when the call is malformed."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict):
        return "<missing>", None, "malformed tool call: expected a function name and arguments"
    name = function.get("name")
    if not isinstance(name, str) or name not in known:
        return str(name), None, f"unknown tool {name!r}; available tools: {sorted(known)}"
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):  # OpenAI-style stringified arguments
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return name, None, "tool arguments are not valid JSON; send a JSON object"
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return name, None, f"tool arguments must be a JSON object, got {type(arguments).__name__}"
    return name, arguments, None


def _json_or_none(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


async def run_agent(
    dataset: str | Path,
    model: ChatModel,
    config: AgentConfig,
    *,
    trace_path: str | Path,
    report_dir: str | Path | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> AgentResult:
    """Run the agent on one CSV and return what it did.

    The MCP server is sandboxed to the CSV's folder; the model refers to the
    file by name.
    """
    csv = Path(dataset).expanduser().resolve()
    if not csv.is_file():
        raise FileNotFoundError(f"dataset not found: {csv}")
    report_dir = Path(report_dir).expanduser().resolve() if report_dir else None
    result = AgentResult(dataset=str(csv), model=config.model, stop_reason="max_steps")
    trace = Trace(Path(trace_path), on_event)
    result.trace_path = str(trace.path)
    started = time.perf_counter()
    trace.write("run_start", dataset=str(csv), config=asdict(config))

    try:
        async with ToolServer(root=csv.parent, report_dir=report_dir) as server:
            tools = [t.as_ollama_tool() for t in server.tools]
            known = {t.name for t in server.tools}
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt(csv.name, config.max_steps)},
            ]
            nudges = 0

            for step in range(1, config.max_steps + 1):
                result.steps = step
                if step == config.max_steps and step > 1:
                    messages.append({"role": "user", "content": LAST_STEP})

                turn_started = time.perf_counter()
                try:
                    reply = await model.chat(messages, tools)
                except ModelError as exc:
                    result.stop_reason, result.error = "model_error", str(exc)
                    trace.write("model_error", step=step, error=str(exc))
                    break

                content = reply.get("content") or ""
                calls = reply.get("tool_calls") or []
                recovered = False
                if not calls and content:
                    calls = _calls_from_content(content)
                    recovered = bool(calls)
                trace.write(
                    "model_reply",
                    step=step,
                    content=content,
                    tool_calls=len(calls),
                    recovered_from_content=recovered,
                    duration_s=round(time.perf_counter() - turn_started, 3),
                )
                assistant: dict[str, Any] = {"role": "assistant", "content": content}
                if calls and not recovered:
                    assistant["tool_calls"] = calls
                messages.append(assistant)

                if not calls:
                    if nudges >= config.max_nudges:
                        result.stop_reason = "no_tool_call"
                        break
                    nudges += 1
                    messages.append({"role": "user", "content": NUDGE})
                    continue

                nudges = 0  # only consecutive text-only replies count
                for call in calls:
                    name, arguments, error = _parse_call(call, known)
                    call_started = time.perf_counter()
                    if error is None:
                        try:
                            outcome = await server.call(name, arguments)
                            text, is_error = outcome.text, outcome.is_error
                        except Exception as exc:  # transport/protocol failure: report, don't crash
                            text, is_error = f"tool call failed: {exc}", True
                    else:
                        text, is_error = f"Error: {error}", True

                    result.tool_calls += 1
                    result.valid_tool_calls += not is_error
                    trace.write(
                        "tool_call",
                        step=step,
                        tool=name,
                        arguments=arguments if error is None else call,
                        valid=not is_error,
                        error_kind=("malformed_call" if error else "tool_error")
                        if is_error
                        else None,
                        result=text,
                        duration_s=round(time.perf_counter() - call_started, 3),
                    )

                    if not is_error and (payload := _json_or_none(text)):
                        if name == CHECK_TOOL and payload.get("rule") not in result.checked_rules:
                            result.checked_rules.append(payload["rule"])
                        if name == REPORT_TOOL:
                            result.report_path = payload.get("report_path")
                            result.final_rules = payload.get("rules", [])

                    shown = text
                    if len(shown) > config.max_tool_result_chars:
                        shown = shown[: config.max_tool_result_chars] + "\n...[truncated]"
                    if recovered:
                        # The model did not use the tool-call channel, so a "tool"
                        # message would have no call to attach to.
                        messages.append({"role": "user", "content": f"Result of {name}:\n{shown}"})
                    else:
                        messages.append({"role": "tool", "tool_name": name, "content": shown})

                if result.report_saved:
                    result.stop_reason = "report_saved"
                    break
    finally:
        result.wall_time_s = round(time.perf_counter() - started, 3)
        trace.write(
            "run_end",
            stop_reason=result.stop_reason,
            steps=result.steps,
            tool_calls=result.tool_calls,
            valid_tool_calls=result.valid_tool_calls,
            report_path=result.report_path,
            wall_time_s=result.wall_time_s,
            error=result.error,
        )
        trace.close()
    return result
