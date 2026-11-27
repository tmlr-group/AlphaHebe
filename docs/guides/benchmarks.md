# ALE-Bench and SkyDiscover launchers

The current examples contain 21 self-contained shell scripts. Each embeds its
unified recipe and sends it to `scripts/run_baseline.py` over stdin. Edit the
script's parameters, use its environment variables or pass explicit `--set`
overrides. The shell rejects an external `--config`; file-based configuration
remains supported by the generic CLI. Dependencies and model services are prepared
separately. See [Quickstart](quickstart.md) for complete usage and defaults.

| Task family | Launchers |
| --- | --- |
| `examples/ale_bench` | `gepa`, `meta_harness`, `naive` |
| `examples/skydiscover_math_optimization/circle_packing` | `gepa`, `meta_harness`, `textgrad`, `skillopt`, `aflow`, `naive` |
| `.../third_autocorr_ineq`, `.../sums_diffs_finite_sets` | The same six methods for each task |

## Task assets and scoring

ALE task/data and official scoring belong to [ALE-Bench](https://github.com/SakanaAI/ALE-Bench).
Set `ALE_TASK` (default `ahc027`). Prepare its dataset/judge prerequisites; the
embedded scorer uses response submission, public search seeds and a separate
final audit. A successful solver response is not an accepted official submission.

For SkyDiscover, set `SKYDISCOVER_ROOT` to a clean checkout at
`700711ec4c37d0be677456f66d38461310c0bcf8` from
[the upstream project](https://github.com/skydiscover-ai/skydiscover).
The source catalog resolves the selected initial program and evaluator. AFlow
also requires its admitted upstream checkout through `AFLOW_ROOT`.

```bash
SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
PYTHON=/absolute/env/bin/python PI_BIN=/absolute/path/to/pi \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh validate
```

`validate` can create runtime directories, a resolved plan and a Meta-Harness
seed workspace; it does not dispatch the model/evaluator. `--help` needs no model,
task assets or provider environment. Run only after the selected prerequisites
and resource authorization are satisfied.

## Budgets and interpretation

Defaults are two optimization iterations, twelve maximum trials, 8,192 solver
tokens, 600 seconds per solver session, eighteen turns and sixteen tool calls.
Reflection, method and outer limits are separately declared in each recipe;
`MAX_TOKENS` changes the solver setting, not every independent budget.
Record the effective plan rather than quoting one token limit for the whole run.

Naive fixed-harness evolution defaults to eighteen sequential solution attempts.
It uses public feedback and the best valid solution to propose the next solution,
then audits the selected result once. It does not optimize the harness, feed the
final audit back to search or support resume. Mathematics audit modes can share
the same objective; this is not proof of held-out generalization.

Ordinary optimization resume requires the original output, configuration and
provider identities. The standalone recipes do not reproduce historical matched
experiments or import their specialized checkpoints. Retain original environments
for historical work; see [recovery](history-and-recovery.md).
