# Method templates

These configurations show how to select a method through the unified baseline
entry point. They are source examples, not installed runtime defaults.

| Files | Purpose |
| --- | --- |
| `none.yaml`, `sft.yaml`, `grpo.yaml`, `codapo.yaml`, `dpo.yaml` | Evaluation and model-update method templates |
| `gepa.yaml`, `meta_harness.yaml`, `textgrad.yaml`, `skillopt.yaml`, `aflow.yaml` | Text and harness optimization templates |
| `smoke_*.yaml` | Small verification recipes with explicit local deployment inputs |
| `agent_driven.yaml`, `numeric_campaign.yaml` | Agent workflow and existing-history numeric campaign examples |

Validate a configured copy with:

```sh
python scripts/run_baseline.py validate \
  --config tests/fixtures/legacy_examples/method_templates/meta_harness.yaml --output out
```

Replace deployment placeholders before using a recipe. Validation checks the
configuration and records a plan; execution remains an explicit command. Keep
runtime defaults beside their owners in `alphahebe/`.

For named experiment-arm settings and the Pi extension seed, see
[comparison recipes](../comparison_recipes/README.md). Verification profiles live
under [tests/profiles](../../../profiles/README.md).
