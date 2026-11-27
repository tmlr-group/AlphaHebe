> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# CoDaPO in Hebe

Select `codapo` in a model recipe and provide `codapo.percentile`,
`codapo.repeat_count` and `codapo.weight_offset`. Baseline experiments use
`algorithm.name: codapo` and `training.codapo`. The native verl composition
uses `algorithm.adv_estimator: codapo` and keeps the knobs under
`alphahebe.codapo`.

`total_steps` counts actor updates. Use an even total to finish every pair.
The first yield (index 0) samples all authorized training tasks and selects
question groups at or above the weight quantile. The next yield repeats
the selected questions in source order to fill the original batch size.
Diana runs independent groups for each repeated dispatch under the newly
published policy. Identical question text shares one selection key, including
when separate benchmark task IDs carry the same text. Missing question identity
or terminal success stops the update.

The estimator uses recomputed old-policy log probabilities for confidence.
Hebe checks them against the native behavior log probabilities on trainable
tokens. The difficulty signal comes from Diana's terminal `correct` field on
each trajectory and is broadcast to its active call rows, as in Apollo PR
#122. The shaped reward still drives the advantage. Legacy reward-derived
success fallbacks in the Apollo integration are excluded from Hebe admission.

## Local CPU checks

The source is Apollo PR #122 at
`956ec1432e5300991d6a1e51fd9c0213244b4233`. The independent v2 reference is
`alphaapollo/core/generation/verl/trainer/ppo/core_algos.py` from
AlphaApollo commit `883f5488611a5b3713d9c0e919c740fdb7800a6f`,
Git blob `c13e1c3e551799930c647d977879b3c1d869015b`.
Use the unchanged reference file with PyTorch and the pinned verl source
`1876b06d0a3e4e71e06230be10af14492ca8a75b` installed.

```sh
HEBE_CODAPO_V2_ORACLE=/absolute/path/to/core_algos.py python -m pytest -q -ra \
  tests/integration/verl/test_codapo.py \
  tests/integration/verl/test_codapo_recipe.py \
  tests/integration/verl/test_mock_grpo_runtime.py
```

The parity test checks the SHA-256 of the reference and compares advantages,
returns and weights element-wise at `atol=1e-5`, `rtol=1e-5`. A missing
reference skips the parity cases. The paired integration test uses Diana's
Runner and scorer and verl's real trainer loop with constructed token output
and a CPU actor test double.

## Mac training

The [Metal validation and replay commands](../validation/mac-codapo-52/README.md)
cover a real small-model paired update with the same CoDaPO weighting and
selection logic.

## CUDA run

Copy [the example recipe](../../tests/profiles/codapo.example.json) and bind
your own checkpoint, training benchmark, task IDs, resources and output
directory. Use a separate held-out Diana envelope for evaluation. In the
verified Linux trainer environment run:

```sh
python examples/model_opt_methods/run_codapo.py \
  --recipe /absolute/path/to/recipe.json --output /absolute/path/to/runs
```

For matched acceptance, freeze the model, task split, seed and runtime revisions
with the pre-migration baseline. Retain the receipt, native metrics, exact
sampling captures and checkpoints. Check `episode/codapo_weight_mean`,
`episode/codapo_selected_count` on the first yield and
`episode/codapo_reorganized_count` on the second. The CUDA acceptance also
requires actual weight changes, checkpoint reload, fresh sampling from the
published policy and comparison with the pre-migration curves. Record invalid
and failed executions from the Diana run artifacts.
