"""Run the full evaluation: baseline and each model on every dataset x seed.

Writes ``results.md`` (tables) and ``results.json`` (raw per-run records).
Runs that could not happen (Ollama down, model not pulled, model error) are
listed as skipped or failed; they are never filled in with made-up numbers.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.config import AgentConfig
from agent.llm import ChatModel, OllamaChat, list_local_models, model_is_available
from agent.loop import run_agent

from .baseline import baseline_rules
from .datasets import DATASETS
from .inject import ERROR_TYPES, inject_errors, write_case
from .metrics import SCORED_TYPES, Counts, Score, detect, score

BASELINE = "baseline (no LLM)"


@dataclass
class Run:
    system: str
    dataset: str
    seed: int
    status: str = "ok"  # ok | skipped | failed
    detail: str = ""
    score: Score = field(default_factory=Score)
    rules: int = 0
    wall_time_s: float = 0.0
    # Agent-only fields.
    steps: int | None = None
    tool_calls: int | None = None
    valid_tool_calls: int | None = None
    report_saved: bool | None = None
    stop_reason: str | None = None
    trace_path: str | None = None

    def to_json(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["score"] = {
            "overall": self.score.overall.__dict__,
            "by_type": {t: c.__dict__ for t, c in self.score.by_type.items()},
        }
        return data


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def render_markdown(runs: list[Run], meta: dict[str, Any]) -> str:
    systems = list(dict.fromkeys(r.system for r in runs))
    ok = {s: [r for r in runs if r.system == s and r.status == "ok"] for s in systems}
    lines = [
        "# dq-agent evaluation results",
        "",
        f"- Generated: {meta['generated']}",
        f"- Machine: {meta['machine']}",
        f"- Datasets: {', '.join(meta['datasets'])}; seeds: {meta['seeds']}; "
        f"error rate per type: {meta['error_rate']}; max steps: {meta['max_steps']}",
        "- Scores are micro-averaged over cells across all completed cases "
        "(see evals/metrics.py for definitions).",
        "",
        "## Summary",
        "",
        "| System | Cases | Precision | Recall | F1 | Tool-call validity | Avg steps | Avg wall time (s) | Report saved |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for system in systems:
        done = ok[system]
        total = sum((r.score for r in done), Score()).overall
        attempted = sum(1 for r in runs if r.system == system)
        calls = sum(r.tool_calls or 0 for r in done)
        valid = sum(r.valid_tool_calls or 0 for r in done)
        is_agent = system != BASELINE
        lines.append(
            f"| {system} | {len(done)}/{attempted} | {_fmt(total.precision)} | {_fmt(total.recall)} "
            f"| {_fmt(total.f1)} "
            f"| {_fmt(valid / calls if calls else None) if is_agent else 'n/a'} "
            f"| {_fmt(_mean([r.steps for r in done if r.steps is not None]), 1) if is_agent else 'n/a'} "
            f"| {_fmt(_mean([r.wall_time_s for r in done]), 1)} "
            f"| {f'{sum(bool(r.report_saved) for r in done)}/{len(done)}' if is_agent else 'n/a'} |"
        )

    lines += ["", "## Precision / recall by error type", ""]
    lines.append("| System | " + " | ".join(SCORED_TYPES) + " |")
    lines.append("|---|" + "---|" * len(SCORED_TYPES))
    for system in systems:
        by_type = sum((r.score for r in ok[system]), Score()).by_type
        cells = [
            f"P {_fmt(by_type[t].precision)} / R {_fmt(by_type[t].recall)}" for t in SCORED_TYPES
        ]
        lines.append(f"| {system} | " + " | ".join(cells) + " |")
    lines += [
        "",
        '"-" means undefined (nothing flagged, or nothing injected). "other" collects false '
        "positives of regex rules, which target no single error type.",
        "",
        "## By dataset",
        "",
        "| System | Dataset | Cases | Precision | Recall | F1 | TP | FP | FN |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for system in systems:
        for dataset in meta["datasets"]:
            done = [r for r in ok[system] if r.dataset == dataset]
            total: Counts = sum((r.score for r in done), Score()).overall
            lines.append(
                f"| {system} | {dataset} | {len(done)} | {_fmt(total.precision)} | {_fmt(total.recall)} "
                f"| {_fmt(total.f1)} | {total.tp} | {total.fp} | {total.fn} |"
            )

    problems = [r for r in runs if r.status != "ok"]
    if problems:
        lines += [
            "",
            "## Skipped and failed runs",
            "",
            "| System | Dataset | Seed | Status | Detail |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r.system} | {r.dataset} | {r.seed} | {r.status} | {r.detail.replace('|', '/')} |"
            for r in problems
        ]
    no_report = [r for r in runs if r.status == "ok" and r.report_saved is False]
    if no_report:
        lines += [
            "",
            f"Note: in {len(no_report)} agent run(s) no report was saved; those runs are scored on "
            "the rules the agent ran with run_check instead.",
        ]
    return "\n".join(lines) + "\n"


async def run_eval(
    models: list[str],
    *,
    seeds: list[int],
    out_dir: Path,
    work_dir: Path,
    config: AgentConfig,
    error_rate: float = 0.03,
    datasets: list[str] | None = None,
    model_factory: Callable[[AgentConfig], ChatModel] | None = None,
    log: Callable[[str], None] = print,
) -> list[Run]:
    """Evaluate the baseline and ``models``; return every run record.

    ``model_factory`` replaces the Ollama client (tests pass a scripted model);
    when it is given, the Ollama availability check is skipped.
    """
    names = datasets or list(DATASETS)
    unknown = set(names) - set(DATASETS)
    if unknown:
        raise ValueError(f"unknown datasets {sorted(unknown)}; choose from {list(DATASETS)}")
    # Checked before the (long) run: results of an earlier run are never overwritten.
    if (out_dir / "results.md").exists() or (out_dir / "results.json").exists():
        raise FileExistsError(f"{out_dir} already holds eval results; choose a new --out")

    unavailable: dict[str, str] = {}
    if models and model_factory is None:
        local = await list_local_models(config.ollama_host)
        for model in models:
            if local is None:
                unavailable[model] = f"Ollama not reachable at {config.ollama_host}"
            elif not model_is_available(model, local):
                unavailable[model] = f"model not pulled (run: ollama pull {model})"
        for model, reason in unavailable.items():
            log(f"! skipping {model}: {reason}")

    runs: list[Run] = []
    for name in names:
        spec = DATASETS[name]()
        for seed in seeds:
            case_dir = work_dir / name / f"seed{seed}"
            injection = inject_errors(spec, seed=seed, rate=error_rate)
            csv = write_case(spec, injection, case_dir)

            started = time.perf_counter()
            rules = baseline_rules(csv)
            run = Run(BASELINE, name, seed, rules=len(rules))
            run.score = score(detect(csv, rules), injection.truth)
            run.wall_time_s = round(time.perf_counter() - started, 3)
            runs.append(run)
            log(f"{name} seed={seed} {BASELINE}: F1={_fmt(run.score.overall.f1)}")

            for model in models:
                run = Run(model, name, seed)
                runs.append(run)
                if model in unavailable:
                    run.status, run.detail = "skipped", unavailable[model]
                    continue
                cfg = replace(config, model=model)
                slug = model.replace(":", "_").replace("/", "_")
                try:
                    result = await run_agent(
                        csv,
                        model_factory(cfg) if model_factory else OllamaChat(cfg),
                        cfg,
                        trace_path=case_dir / "traces" / f"{slug}.jsonl",
                        report_dir=case_dir / "reports" / slug,
                    )
                except Exception as exc:  # one broken run must not lose the others
                    run.status, run.detail = "failed", f"{type(exc).__name__}: {exc}"
                    log(f"{name} seed={seed} {model}: FAILED {run.detail}")
                    continue
                run.steps, run.tool_calls = result.steps, result.tool_calls
                run.valid_tool_calls, run.report_saved = (
                    result.valid_tool_calls,
                    result.report_saved,
                )
                run.stop_reason, run.trace_path = result.stop_reason, result.trace_path
                run.wall_time_s = result.wall_time_s
                if result.stop_reason == "model_error":
                    run.status, run.detail = "failed", result.error or "model error"
                    log(f"{name} seed={seed} {model}: FAILED {run.detail}")
                    continue
                final = result.final_rules if result.report_saved else result.checked_rules
                run.rules = len(final)
                run.score = score(detect(csv, final), injection.truth)
                log(
                    f"{name} seed={seed} {model}: F1={_fmt(run.score.overall.f1)} "
                    f"steps={result.steps} stop={result.stop_reason} time={result.wall_time_s:.0f}s"
                )

    meta = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "machine": f"{platform.platform()} ({platform.machine()})",
        "datasets": names,
        "seeds": seeds,
        "error_rate": error_rate,
        "error_types": list(ERROR_TYPES),
        "max_steps": config.max_steps,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.md").write_text(render_markdown(runs, meta), encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "runs": [r.to_json() for r in runs]}, indent=1), encoding="utf-8"
    )
    log(f"wrote {out_dir / 'results.md'}")
    return runs
