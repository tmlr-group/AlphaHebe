# Experiment configuration and dispatch

This package reads baseline or unified experiment specifications, checks method
capabilities, resolves bounded plans, and dispatches to existing workflow owners.
Run the source CLI with `python scripts/run_baseline.py --help`.

| Files | Responsibility |
| --- | --- |
| `config.py`, `unified.py` | Parse specifications, apply declared overrides and record effective budgets and capabilities. |
| `dispatch.py`, `runner.py` | Compose the selected method, target and evaluator, execute a bounded run, and retain its reports. |
| `offline.py` | Admit existing frozen training inputs and validate the offline DPO plan before dispatch. |

Method templates and frozen experiment arms are indexed in
[source examples](../../../examples/README.md). Benchmark task rules and source catalogs live
with the [ALE and SkyDiscover examples](../../../examples/text_opt_methods/harness_optimization).
SkyDiscover-specific baseline CLI flags load that optional source catalog only
when selected. Ordinary baseline validation uses the installed Hebe package.
