"""Command line: ``dq-agent run``, ``dq-agent eval``, ``dq-agent generate``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .llm import OllamaChat
from .loop import run_agent


def _print_event(record: dict[str, Any]) -> None:
    """Live one-line view of the trace."""
    event = record["event"]
    if event == "tool_call":
        mark = "ok " if record["valid"] else "ERR"
        args = json.dumps(record["arguments"], ensure_ascii=False, default=str)
        print(f"  [{record['step']:>2}] {mark} {record['tool']} {args[:160]}")
        if not record["valid"]:
            print(f"         -> {record['result'][:200]}")
    elif event == "model_reply" and not record["tool_calls"] and record["content"]:
        print(f"  [{record['step']:>2}] model said: {record['content'][:200]!r}")
    elif event == "model_error":
        print(f"  model error: {record['error']}")


def _config(args: argparse.Namespace, **extra: Any) -> AgentConfig:
    return AgentConfig.from_env(max_steps=args.max_steps, ollama_host=args.host, **extra)


def cmd_run(args: argparse.Namespace) -> int:
    csv = Path(args.csv).expanduser().resolve()
    if not csv.is_file():
        print(f"error: no such file: {csv}", file=sys.stderr)
        return 2
    report_dir = Path(args.report_dir).resolve()

    if args.baseline:
        from evals.baseline import baseline_rules
        from server import tools

        rules = baseline_rules(csv)
        saved = tools.save_report(
            str(csv), [{"rule": r} for r in rules], ws=tools.Workspace(None, report_dir)
        )
        print(f"baseline: {saved['rules_checked']} rules, {saved['rules_failing']} failing")
        print(f"report: {saved['report_path']}")
        return 0

    config = _config(args, model=args.model)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    trace = Path(args.trace) if args.trace else Path("traces") / f"{csv.stem}-{stamp}.jsonl"
    print(f"model: {config.model}  dataset: {csv.name}  max steps: {config.max_steps}")
    result = asyncio.run(
        run_agent(
            csv,
            OllamaChat(config),
            config,
            trace_path=trace,
            report_dir=report_dir,
            on_event=_print_event,
        )
    )
    validity = result.tool_call_validity
    print(
        f"\nstopped: {result.stop_reason}  steps: {result.steps}  "
        f"tool calls: {result.valid_tool_calls}/{result.tool_calls} valid"
        + (f" ({validity:.0%})" if validity is not None else "")
        + f"  time: {result.wall_time_s:.1f}s"
    )
    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
    print(f"trace:  {result.trace_path}")
    print(f"report: {result.report_path or '(none saved)'}")
    return 0 if result.report_saved else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from evals.run_eval import run_eval

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else None
    out = Path(args.out) if args.out else default_eval_dir(args.label)
    try:
        runs = asyncio.run(
            run_eval(
                models,
                seeds=seeds,
                out_dir=out,
                work_dir=Path(args.work_dir) if args.work_dir else out / "work",
                config=_config(args),
                error_rate=args.error_rate,
                datasets=datasets,
            )
        )
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if all(r.status == "ok" for r in runs) else 1


def default_eval_dir(label: str | None = None, now: datetime | None = None) -> Path:
    """``results/<date>_<time>[-label]``: every eval run gets its own folder."""
    name = (now or datetime.now()).strftime("%Y-%m-%d_%H%M")
    if label:
        name += "-" + "".join(c if c.isalnum() or c in "._-" else "-" for c in label)
    return Path("results") / name


def cmd_generate(args: argparse.Namespace) -> int:
    from evals.datasets import DATASETS
    from evals.inject import inject_errors, write_tables, write_truth

    out = Path(args.out)
    for name, build in DATASETS.items():
        spec = build()
        write_tables(spec, spec.frame, out / "clean" / name)
        dirty = inject_errors(spec, seed=args.seed, rate=args.error_rate)
        csv = write_tables(spec, dirty.frame, out / "dirty" / name)
        write_truth(dirty, out / "ground_truth" / f"{name}.json")
        print(f"{csv}  ({len(dirty.frame)} rows, {len(dirty.truth)} injected errors)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dq-agent", description="Local data-quality agent (Ollama + MCP tools)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--max-steps", type=int, help="model turns per run (default 20)")
        p.add_argument("--host", help="Ollama URL (default http://localhost:11434)")

    run = sub.add_parser("run", help="profile a CSV, check rules and write a report")
    run.add_argument("csv")
    run.add_argument("--model", help="Ollama model (default: $DQ_AGENT_MODEL or llama3.2:3b)")
    run.add_argument("--report-dir", default="reports")
    run.add_argument("--trace", help="JSONL trace path (default traces/<name>-<time>.jsonl)")
    run.add_argument(
        "--baseline", action="store_true", help="use the no-LLM heuristic instead of a model"
    )
    common(run)
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval", help="evaluate models against the no-LLM baseline")
    ev.add_argument(
        "--models", default="", help="comma-separated Ollama models; empty = baseline only"
    )
    ev.add_argument("--seeds", default="0,1,2", help="injection seeds (default 0,1,2)")
    ev.add_argument(
        "--datasets", help="comma-separated subset of: customers,orders,sensor_readings"
    )
    ev.add_argument("--error-rate", type=float, default=0.03, help="share of rows per error type")
    ev.add_argument(
        "--out", help="results folder (default results/<date>_<time>[-label]); must be new"
    )
    ev.add_argument("--label", help="suffix for the default results folder, e.g. clearer-errors")
    ev.add_argument(
        "--work-dir", help="where eval cases and traces are written (default <out>/work)"
    )
    common(ev)
    ev.set_defaults(func=cmd_eval)

    gen = sub.add_parser("generate", help="write the sample datasets (clean and dirty) to data/")
    gen.add_argument("--out", default="data")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--error-rate", type=float, default=0.03)
    gen.set_defaults(func=cmd_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
