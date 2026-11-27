# Benchmark launchers

The 21 scripts embed unified recipes, accepting environment variables and `--set`
overrides. They reject external `--config`; file-based recipes use the generic CLI.
See [Quickstart](quickstart.md) for commands, defaults and fixed-solution modes.

| Task family | Launchers |
| --- | --- |
| `examples/ale_bench` | `gepa`, `meta_harness`, `naive` |
| `examples/skydiscover_math_optimization/circle_packing` | `gepa`, `meta_harness`, `textgrad`, `skillopt`, `aflow`, `naive` |
| `.../third_autocorr_ineq`, `.../sums_diffs_finite_sets` | The same six methods for each task |

## Task assets and scoring

- **ALE-Bench:** prepare [upstream](https://github.com/SakanaAI/ALE-Bench) data and
  judge dependencies. `ALE_TASK` defaults to `ahc027`. The scorer evaluates submitted
  responses with public search seeds and a separate final audit.
- **SkyDiscover:** set `SKYDISCOVER_ROOT` to a clean
  [upstream](https://github.com/skydiscover-ai/skydiscover) checkout at
  `700711ec4c37d0be677456f66d38461310c0bcf8`. The catalog resolves each starting
  program and evaluator. AFlow also needs an admitted `AFLOW_ROOT` checkout.

```bash
SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
PYTHON=/absolute/env/bin/python PI_BIN=/absolute/path/to/pi \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh validate
```

`validate` may create directories, a plan and a Meta-Harness seed, without model
or evaluator dispatch. `--help` needs no deployment inputs.

## Budgets and results

Solver, reflection, method and outer limits are separate; retain the effective
plan. See [budget ownership](../reference/configuration.md). A completed response
still needs a valid official score. Final audit feedback must not enter search;
mathematics audits can share the search objective and do not prove held-out gains.

These recipes do not reproduce historical matched experiments or migrate their
checkpoints. Keep original environments for that work; see [recovery](history-and-recovery.md).
