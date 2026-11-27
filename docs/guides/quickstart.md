# Text optimization shell launchers

`examples` contains only `run_<method>.sh` scripts. They call the existing `scripts/run_baseline.py` unified compiler and runner; they contain no search loop, scorer or recovery implementation. Install the selected [provider profile](installation.md) first.

## Configuration

Supply a caller-owned `alphahebe.baseline-unified.v1` YAML file with `mode: optimization` and `measurement.benchmark`. The selected method's artifact and optimizer configuration must match its capability: GEPA/TextGrad/SkillOpt use a prompt, Meta-Harness uses caller-owned source, and AFlow uses its admitted workflow and upstream checkout.

The file owns deployment, model endpoints, credentials by environment-variable name, explicit budgets, scoring, source workspaces and provider prerequisites. The shell fixes only the method and task. Existing unified [baseline configuration](baselines.md) describes these fields. No task defaults or automatic model downloads are introduced.

## ALE-Bench

```bash
ALE_TASK=ahc027 PYTHON=/absolute/env/bin/python \
  bash examples/ale_bench/run_gepa.sh validate \
  --config /absolute/unified.yaml --output /absolute/new-plan

ALE_TASK=ahc027 PYTHON=/absolute/env/bin/python \
  bash examples/ale_bench/run_gepa.sh run \
  --config /absolute/unified.yaml --output /absolute/new-run
```

`run_meta_harness.sh` selects Meta-Harness. `ALE_TASK` must name one `ahcNNN` problem. Its benchmark name and problem ID override the corresponding benchmark fields in the supplied configuration.

## SkyDiscover mathematics

```bash
SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover PYTHON=/absolute/env/bin/python \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh validate \
  --config /absolute/unified.yaml --output /absolute/new-plan
```

The three subdirectories are `circle_packing`, `third_autocorr_ineq` and `sums_diffs_finite_sets`. Each provides GEPA, Meta-Harness, TextGrad, SkillOpt and AFlow launchers. Choose `run` to execute after validation. The existing catalog verifies the caller-selected clean upstream checkout at `700711ec4c37d0be677456f66d38461310c0bcf8`; task assets and evaluators remain upstream. Do not combine this catalog selection with separately supplied search/promotion envelopes.

All scripts support `--help` before requiring deployment inputs. Additional unified CLI arguments, including `--resume` and `--set PATH=VALUE`, are forwarded. Task/method selection remains fixed by the launcher. Output, seeds, budgets and retention choices come from the supplied configuration.

## Retired matched protocols

The bespoke #142/#151 matched loops, fixed-Pi CLI, per-round supervisors, model-output retries and example-specific checkpoint import/recovery are retired. These shell launchers run the generic baseline workflow and do not claim to reproduce those old protocols. Keep historical outputs and their [original source revision](https://example.invalid/private-reference) for historical continuation. Generic optimization journals, budgets and supported resume behavior remain owned by Hebe's normal lifecycle/runs components.
