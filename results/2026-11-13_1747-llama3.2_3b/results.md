# dq-agent evaluation results

- Generated: 2026-11-13T17:47:54
- Machine: macOS-27.2.1-arm64-arm-64bit (arm64)
- Datasets: customers, orders, sensor_readings; seeds: [0, 1, 2]; error rate per type: 0.03; max steps: 20
- Scores are micro-averaged over cells across all completed cases (see evals/metrics.py for definitions).

## Summary

| System | Cases | Precision | Recall | F1 | Tool-call validity | Avg steps | Avg wall time (s) | Report saved |
|---|---|---|---|---|---|---|---|---|
| baseline (no LLM) | 9/9 | 0.86 | 0.97 | 0.91 | n/a | n/a | 0.0 | n/a |
| llama3.2:3b | 9/9 | 0.11 | 0.43 | 0.17 | 0.38 | 7.8 | 58.5 | 6/9 |

## Precision / recall by error type

| System | null | duplicate | out_of_range | bad_date | invalid_category | broken_fk | other |
|---|---|---|---|---|---|---|---|
| baseline (no LLM) | P 1.00 / R 1.00 | P 0.71 / R 1.00 | P 0.62 / R 0.82 | P 1.00 / R 1.00 | P 1.00 / R 1.00 | P 1.00 / R 1.00 | P - / R - |
| llama3.2:3b | P 0.01 / R 0.22 | P 0.12 / R 0.33 | P 1.00 / R 0.32 | P 1.00 / R 0.67 | P 1.00 / R 0.43 | P 1.00 / R 0.67 | P - / R - |

"-" means undefined (nothing flagged, or nothing injected). "other" collects false positives of regex rules, which target no single error type.

## By dataset

| System | Dataset | Cases | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|
| baseline (no LLM) | customers | 3 | 0.78 | 0.94 | 0.86 | 127 | 35 | 8 |
| baseline (no LLM) | orders | 3 | 0.78 | 0.98 | 0.87 | 212 | 59 | 4 |
| baseline (no LLM) | sensor_readings | 3 | 0.99 | 0.97 | 0.98 | 263 | 4 | 7 |
| llama3.2:3b | customers | 3 | 0.12 | 0.41 | 0.19 | 56 | 395 | 79 |
| llama3.2:3b | orders | 3 | 0.10 | 0.46 | 0.16 | 100 | 915 | 116 |
| llama3.2:3b | sensor_readings | 3 | 0.11 | 0.41 | 0.17 | 111 | 940 | 159 |

Note: in 3 agent run(s) no report was saved; those runs are scored on the rules the agent ran with run_check instead.

<!-- Restored on 2026-12-22 from a copy shown in a Claude Code session: the original was overwritten by the next eval run. results.json for this run was lost. -->
