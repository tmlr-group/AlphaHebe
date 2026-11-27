# Experiment configuration and dispatch

This package reads baseline or unified experiment specifications, checks method
capabilities, resolves bounded plans, and dispatches to existing workflow owners.
Run the source CLI with `python scripts/run_baseline.py --help`.

| Files | Responsibility |
| --- | --- |
| `config.py`, `unified.py` | Parse specifications, apply declared overrides and record effective budgets and capabilities. |
| `dispatch.py`, `runner.py` | Compose the selected method, target and evaluator, execute a bounded run, and retain its reports. |
| `offline.py` | Admit existing frozen training inputs and validate the offline DPO plan before dispatch. |

Current [source examples](../../../examples) are self-contained shell launchers.
Each embeds a unified recipe, accepts deployment/settings overrides and feeds the
recipe to the generic CLI over stdin. The generic CLI also accepts config files.
These standalone defaults do not reproduce retired matched experiment arms.
The [benchmark guide](../../../docs/guides/benchmarks.md) documents task sources
and the [configuration reference](../../../docs/reference/configuration.md)
describes ownership and budgets.
SkyDiscover-specific baseline CLI flags load that optional source catalog only
when selected. Ordinary baseline validation uses the installed Hebe package.
