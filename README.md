# dq-agent

A local data-quality agent. A small language model served by [Ollama](https://ollama.com)
inspects a messy CSV through [MCP](https://modelcontextprotocol.io) tools: it profiles the
file, proposes validation rules, runs them, looks at what failed and writes a report.

Two design decisions carry the project:

- **The model never judges data.** Every number comes from deterministic pandas code behind
  an MCP tool. The model only decides which tool to call and with what arguments.
- **The model never writes code.** Rules are a seven-type JSON schema, validated before they
  run. A bad rule gets a specific error message back so the model can fix it.

Everything runs on your machine. No API keys, no cloud services, no paid APIs.

The part to look at first is the [evaluation harness](#evaluation): labelled error
injection, per-error-type precision and recall, and a no-LLM baseline that the agent has to
beat to justify itself.

## Architecture

```mermaid
flowchart LR
    subgraph agent["agent/ (MCP client)"]
        CLI["dq-agent CLI"] --> LOOP["Agent loop<br/>step cap, error feedback"]
        LOOP --> TRACE[("JSONL trace")]
    end
    subgraph ollama["Ollama (local)"]
        LLM["3-4B model<br/>with tool calling"]
    end
    subgraph server["server/ (MCP server, stdio)"]
        TOOLS["profile_dataset<br/>sample_rows<br/>run_check<br/>get_failures<br/>save_report"]
        RULES["Rule schema<br/>validation"]
        PANDAS["Deterministic<br/>pandas checks"]
        TOOLS --> RULES --> PANDAS
    end
    LOOP -- "messages + tool list" --> LLM
    LLM -- "tool calls" --> LOOP
    LOOP -- "call_tool (stdio)" --> TOOLS
    PANDAS --> CSV[("CSV files<br/>(sandboxed folder)")]
    TOOLS --> REPORT[("Markdown report")]

    subgraph evals["evals/"]
        GEN["Clean datasets<br/>+ seeded error injector"] --> TRUTH[("Ground truth")]
        BASE["No-LLM baseline"]
        METRICS["Precision / recall<br/>by error type"]
    end
    GEN --> CSV
    TRUTH --> METRICS
    BASE --> METRICS
    LOOP -. "final rules" .-> METRICS
    METRICS --> RESULTS[("results/*/results.md")]
```

One run looks like this:

1. `agent/` starts `server/` as a subprocess and reads its tool list over MCP.
2. The tool list goes to the Ollama model together with the task.
3. The model answers with tool calls; the loop executes them over MCP and feeds the results
   back. Unknown tools, non-object arguments and rejected rules come back as error text, not
   exceptions.
4. The loop stops when `save_report` succeeds, when the step cap is reached, or when the
   model stops calling tools. Every model reply and tool call is in the JSONL trace.

### Repository layout

| Path | Contents |
|---|---|
| `server/rules.py` | Rule schema, validation, evaluation |
| `server/tools.py` | The five tools as plain functions, plus the path sandbox |
| `server/main.py` | MCP server (FastMCP, stdio) wrapping those functions |
| `agent/loop.py` | Agent loop, trace, malformed-call handling |
| `agent/llm.py` | `ChatModel` protocol and the Ollama client |
| `agent/mcp_client.py` | Spawns the server and calls tools |
| `agent/cli.py` | `dq-agent run / eval / generate` |
| `evals/datasets.py` | Three clean synthetic datasets, generated in code |
| `evals/inject.py` | Seeded, labelled error injection |
| `evals/baseline.py` | No-LLM heuristic rules from the profile |
| `evals/metrics.py` | Scoring definitions |
| `evals/run_eval.py` | Full evaluation, writes `results/` |
| `tests/` | pytest suite; needs no Ollama |
| `data/` | Sample output of `dq-agent generate` (clean, dirty, ground truth) |
| `results/` | One folder per `dq-agent eval` run; the `results.md` summaries are committed |

### Rules

```json
{"type": "not_null",    "column": "id"}
{"type": "unique",      "column": "id"}
{"type": "in_range",    "column": "age", "min": 0, "max": 120}
{"type": "in_set",      "column": "status", "values": ["open", "closed"]}
{"type": "regex",       "column": "email", "pattern": "[^@]+@[^@]+"}
{"type": "date_format", "column": "created", "format": "%Y-%m-%d"}
{"type": "foreign_key", "column": "customer_id", "ref_path": "customers.csv", "ref_column": "customer_id"}
```

- Empty cells are null. Only `not_null` fails on them; every other rule skips them.
- `in_range` bounds are inclusive; `min` or `max` may be omitted; non-numeric text fails.
- `in_set` is case-sensitive. `regex` must match the whole value.
- `date_format` is strict: the value must parse and round-trip (`2024-1-5` fails `%Y-%m-%d`).
- `unique` flags the second and later occurrences of a value.
- Unknown fields, unknown columns and wrong types are rejected with a message that names the
  problem and the allowed alternatives.

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and Ollama for anything that
involves a model. Tests and the baseline need neither Ollama nor a network connection.

```bash
uv sync
```

```bash
uv run pytest
```

For the agent, install Ollama (`brew install ollama` on macOS, or the installer from
ollama.com), start it, and pull a model that supports tool calling:

```bash
ollama pull llama3.2:3b
```

The default model is `llama3.2:3b` (about 2 GB on disk). Developed on an Apple M3 Pro with
18 GB of RAM; with the default 8192-token context a 3-4B model stays within roughly 3-4 GB.

### Configuration

| Setting | Environment variable | CLI flag | Default |
|---|---|---|---|
| Model | `DQ_AGENT_MODEL` | `--model` | `llama3.2:3b` |
| Ollama URL | `OLLAMA_HOST` | `--host` | `http://localhost:11434` |
| Step cap (model turns) | `DQ_AGENT_MAX_STEPS` | `--max-steps` | `20` |
| Context window | `DQ_AGENT_NUM_CTX` | | `8192` |
| Temperature / seed | `DQ_AGENT_TEMPERATURE` / `DQ_AGENT_SEED` | | `0` / `0` |
| Per-call timeout (s) | `DQ_AGENT_TIMEOUT` | | `300` |

## Usage

Run the agent on a CSV:

```bash
uv run dq-agent run data/dirty/orders/orders.csv
```

It prints each tool call as it happens, then the paths of the report (`reports/`) and the
trace (`traces/`). The server can read only the folder the CSV is in; other CSVs in that
folder are offered to the model as foreign-key references.

Run the no-LLM baseline on the same file (works without Ollama):

```bash
uv run dq-agent run data/dirty/orders/orders.csv --baseline
```

Regenerate the sample data:

```bash
uv run dq-agent generate
```

## Evaluation

```bash
uv run dq-agent eval --models llama3.2:3b,qwen3:4b
```

This runs the baseline and every listed model on 3 datasets x 3 seeds and writes a new
folder `results/<date>_<time>[-label]/`: `results.md` (the tables, committed to git),
`results.json` (raw per-run records) and `work/` (the generated cases, traces and reports);
the last two are git-ignored. Name the folder with `--label`, or pick one with `--out`; an
eval never writes into a folder that already holds results. Models that are not pulled, or
an Ollama that is not running, show up as skipped rows; nothing is estimated. Use `--seeds`,
`--datasets`, `--error-rate` and `--max-steps` to change the setup, and `--models ""` for
the baseline alone.

### How it is measured

- **Datasets** (`evals/datasets.py`): `customers` (300 rows), `orders` (400 rows, references
  `customers.csv`) and `sensor_readings` (500 rows, references `devices.csv`), generated from
  a fixed seed. Each has a mostly-empty optional column, and `orders.unit_price` is
  heavy-tailed, so "no nulls anywhere" and plain outlier rules are wrong on clean data.
- **Injection** (`evals/inject.py`): for each seed, about 3% of rows receive each of six
  error types: nulls, duplicate rows, out-of-range numbers, malformed dates, invalid
  categories, broken foreign keys. One error per cell. Each is recorded as
  `(row, column, type, original, injected)`. Ground truth is written outside the folder the
  server can read.
- **Detections**: the cells that fail at least one rule in the agent's saved report. If a run
  ends without a report, the rules it executed with `run_check` are used and the run is
  counted as "report not saved".
- **Precision / recall** are computed over cells, overall and per error type
  (`evals/metrics.py` has the exact definitions). A tested invariant backs the labels: the
  rules implied by each dataset's contract flag exactly the injected cells.
- **Tool-call validity**: share of tool calls with a known tool name and arguments the
  server accepted.
- **Steps** are model turns; **wall time** covers the whole run including server start-up.
- **Baseline** (`evals/baseline.py`): fixed thresholds over the profile. `not_null` when at
  most 10% of a column is empty, `unique` at 95% distinct, Tukey fences (3 x IQR) for numbers,
  `in_set` from values above 1% frequency, the detected date format, and a foreign key when a
  same-named unique column exists in a sibling file.

### Results

One run of `dq-agent eval --models llama3.2:3b` on 2026-11-13: 3 datasets x 3 seeds, 3% error
rate per type, 20-step cap. Apple M3 Pro, 18 GB RAM, Ollama 0.40.16. Full tables:
[results/2026-11-13_1747-llama3.2_3b/results.md](results/2026-11-13_1747-llama3.2_3b/results.md).

| System | Cases | Precision | Recall | F1 | Tool-call validity | Avg steps | Avg wall time (s) | Report saved |
|---|---|---|---|---|---|---|---|---|
| baseline (no LLM) | 9/9 | 0.86 | 0.97 | 0.91 | n/a | n/a | 0.0 | n/a |
| llama3.2:3b | 9/9 | 0.11 | 0.43 | 0.17 | 0.38 | 7.8 | 58.5 | 6/9 |

| System | null | duplicate | out_of_range | bad_date | invalid_category | broken_fk |
|---|---|---|---|---|---|---|
| baseline (no LLM) | P 1.00 / R 1.00 | P 0.71 / R 1.00 | P 0.62 / R 0.82 | P 1.00 / R 1.00 | P 1.00 / R 1.00 | P 1.00 / R 1.00 |
| llama3.2:3b | P 0.01 / R 0.22 | P 0.12 / R 0.33 | P 1.00 / R 0.32 | P 1.00 / R 0.67 | P 1.00 / R 0.43 | P 1.00 / R 0.67 |

The agent loses clearly to the baseline with this model. What the traces show:

- **Precision** is sunk by two rule choices: `not_null` on the optional, mostly-empty columns
  (`coupon_code`, `referral_code`, `maintenance_note`) and `unique` on the foreign-key column
  `customer_id` in `orders`. Its range, date, category and foreign-key rules had no false
  positives.
- **Recall** is low because the model reports only a handful of rules per file and leaves most
  columns unchecked. In 3 of 9 runs it never saved a report.
- **Tool-call validity** is 0.38 because of `save_report`: 32 of the 33 invalid calls omitted
  `path` or sent `findings` in the wrong shape, often repeatedly until the step cap.

This is a single run of one 3B model with a prompt that has had one round of adjustment (a
firmer reminder after text-only replies), so treat it as a starting point, not a verdict on
the approach.

## Use the MCP server from another client

The server is a standard stdio MCP server and does not depend on the agent. Set
`DQ_AGENT_ROOT` to the folder that holds your CSVs; the tools refuse paths outside it.
`DQ_AGENT_REPORT_DIR` (optional) is where reports are written.

Claude Desktop (`claude_desktop_config.json`), Cursor (`.cursor/mcp.json`) and other clients
that use the `mcpServers` format:

```json
{
  "mcpServers": {
    "dq-agent": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/dq-agent", "dq-agent-server"],
      "env": {
        "DQ_AGENT_ROOT": "/absolute/path/to/your/csv/folder",
        "DQ_AGENT_REPORT_DIR": "/absolute/path/to/your/csv/folder/reports"
      }
    }
  }
}
```

Claude Code:

```bash
claude mcp add dq-agent -e DQ_AGENT_ROOT=/absolute/path/to/your/csv/folder -- uv run --directory /absolute/path/to/dq-agent dq-agent-server
```

To poke at it by hand, use the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector uv run dq-agent-server
```

## Known limitations

- **Synthetic evaluation only.** Errors are injected independently and uniformly at random,
  one per cell. Real data has correlated, systematic errors (a whole day of bad timestamps, a
  renamed category). Scores here say how well a system recovers this error model, not how it
  does on your data.
- **Clean datasets are small and generated**, with self-describing column names. Small models
  lean on names like `age` and `humidity_pct`; expect worse results on cryptic schemas.
- **Labelling choices affect precision.** A duplicated row is labelled once, on its key
  column. A `unique` rule on another column of that row (say `email`) flags a cell that is
  counted as a false positive, although it is arguably a real duplicate.
- **Rules are single-column.** No cross-column checks (`end >= start`), no conditional rules,
  no row-count or freshness checks, no composite keys.
- **Tool-call validity counts server acceptance.** The server tolerates a rule passed as a
  JSON string; such calls count as valid. Tool calls written as JSON text in the reply body
  are recovered and counted, and marked `recovered_from_content` in the trace.
- **Regex rules run the model's pattern** with Python's `re`. Patterns are length-capped and
  compiled before use but not protected against catastrophic backtracking. That is acceptable
  for a local tool, not for a shared service.
- **Whole-file, in-memory pandas.** Each tool call re-reads the CSV. Fine for files up to a
  few hundred MB; no chunking or sampling.
- **Small models are inconsistent.** Temperature and seed are fixed, but Ollama output is not
  guaranteed to be identical across versions or hardware, and the step cap can cut a run
  short. Evaluate over several seeds and read the "report saved" column.
- **Type inference is heuristic.** A column is numeric if at least 95% of its values parse as
  numbers, and a date if at least 80% match one of eight common formats.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

The tests cover every tool, rule validation and evaluation, the MCP server over real stdio,
the error injector, the metrics, the baseline, the agent loop with a scripted model, and the
CLI. None of them needs Ollama.
