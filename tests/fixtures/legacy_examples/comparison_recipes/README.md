# Comparison recipes

These files preserve the settings for named Pi and DeepSeek experiment arms on
ALE, EvoX, and HLE. Model choices, rewards, budgets, and training settings belong
to each recipe; moving the files does not change those settings.

Use the recipe filename to select its harness, method, and workload. Replace
machine-specific checkpoint, endpoint, trainer, and external repository paths
in a copy before validating or running it:

```sh
python scripts/run_baseline.py validate \
  --config tests/fixtures/legacy_examples/comparison_recipes/pi_qwen_none_ale.yaml --output out
```

`pi_extension_baseline/` is the frozen extension workspace seed for the
`meta_harness` arms. Its relative location beside those recipes is intentional.
Before using it, follow the preparation comments in
`pi_qwen_meta_harness_ale.yaml` to create a clean, independent Git repository.
The seed under `examples/skydiscover_math_optimization/` belongs to a
separate example and becomes its own mutable workspace.

For general method templates, see [method templates](../method_templates/README.md).
Verification profiles live under [tests/profiles](../../../profiles/README.md).
