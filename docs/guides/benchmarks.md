# Benchmark launchers and evidence

Current `examples/` contains only 17 shell entrypoints. They select a task/method
and call the unified baseline runner with your configuration. They do not define
a matched-comparison protocol, model service or scoring implementation.

| Family | Task selection | Methods |
| --- | --- | --- |
| ALE-Bench | `ALE_TASK=ahcNNN` | `run_gepa.sh`, `run_meta_harness.sh` |
| SkyDiscover mathematics | `circle_packing`, `third_autocorr_ineq`, `sums_diffs_finite_sets` directories | GEPA, Meta-Harness, TextGrad, SkillOpt and AFlow |

Each accepts `[validate|run] --config FILE --output NEW_DIR`; `--help` needs no
provider. `PYTHON` selects the verified interpreter. Additional unified arguments
are forwarded, but task/method selection remains fixed by the launcher.

## Sources and prerequisites

ALE uses the [ALE-Bench project](https://github.com/SakanaAI/ALE-Bench), its task
assets and official judge. The optional dependency is pinned in `pyproject.toml`.
Install the selected native harness and judge/runtime prerequisites separately.
Keep public-search and private-seed promotion protocols explicit; training routes
can additionally require disjoint problem inventories.

SkyDiscover uses the [upstream repository](https://github.com/skydiscover-ai/skydiscover)
at `700711ec4c37d0be677456f66d38461310c0bcf8`. `SKYDISCOVER_ROOT` must name the
clean pinned checkout. The adjacent source catalog validates task assets and
evaluator paths. Do not combine catalog selection with separately declared
search/promotion envelopes.

```bash
SKYDISCOVER_ROOT=/absolute/path/to/skydiscover PYTHON="$VIRTUAL_ENV/bin/python"   bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh validate   --config experiment.yaml --output runs/sky-plan-001
```

Supply a compatible artifact for the selected method. Meta-Harness requires your
own clean source workspace and entrypoint; AFlow requires its admitted workflow
and upstream source. The distribution does not provide the retired seed files
or frozen experiment settings.

## Scoring and comparisons

Circle packing maximizes valid radii sum. For C3, distinguish raw C3 minimization
from an evaluator's higher-is-better transformed score. Sum-difference tasks use
the selected evaluator's C6 bound. Do not reverse direction based only on a task
name. Retain the evaluator revision and score definition in the resolved record.

At the selected SkyDiscover revision, some train/test modes share the same
evaluation behavior. Calling one phase promotion does not by itself establish
held-out evidence. Document an actually independent split before making that
claim. Scientific comparisons additionally need matched tasks, seeds, models,
budgets and valid completed measurements.

The old bespoke matrix/matched/round runners and their checkpoint import paths
are retired. Keep their original source/settings for historical work; these shell
launchers do not claim protocol equivalence. See [release notes](../release-notes.md)
and [validation scope](../reference/validation.md).
