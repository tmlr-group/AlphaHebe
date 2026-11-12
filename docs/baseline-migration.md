# Unified baseline configuration migration

`python scripts/run_baseline.py` is the public entry point. Existing baseline YAML
files remain readable through a migration layer; they are compiled into the same
`resolved-plan.json` as the unified schema and are not a second runtime.

The legacy sections map as follows:

| Legacy key | Unified key |
| --- | --- |
| `algorithm.name` | `method` |
| `harness` + `model` | `target` |
| `harness.source` | `artifact.source` (Meta-Harness) |
| `harness.config.system_prompt` | `artifact.prompt` |
| `harness.config.workflow` | `artifact.workflow` (AFlow) |
| `algorithm.optimizer` | `optimizer` |
| `proposer` and optimizer reflection | `internal_models` |
| `benchmark` | `measurement.benchmark` |
| `benchmark.num_samples` | `measurement.search_samples` |
| `benchmark.promotion_num_samples` | `measurement.promotion_samples` |
| `training` | `training` |
| `max_trials` | `search.max_trials` |

New configurations should declare `method`, `mode`, `target`, `artifact`, and the
other unified sections directly. Defaults are applied first, YAML next, and
explicit dotted CLI overrides last:

```bash
python scripts/run_baseline.py validate \
  --config configs/baseline/meta_harness.yaml \
  --output out/meta \
  --set search.iterations=2
python scripts/run_baseline.py run \
  --config configs/baseline/meta_harness.yaml \
  --output out/meta
```

`validate` writes only the requested configuration, resolved plan, capability
matrix, and option ledger. It does not start a model, evaluator, trainer,
container, or optimizer. `run_meta_matrix.py` remains for the published issue
#38 matrix; passing `--config` routes its plan/run commands through the same
compiler for compatibility.

Credentials must be referenced with `*_env` keys and are never persisted in a
requested or resolved plan. Resume requires the original identity and a new
output directory is required for any identity-changing configuration.
