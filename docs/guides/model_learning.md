# Model learning and checkpoint selection

Hebe separates algorithm/data semantics from training engines and evaluation.
Algorithms live under `alphahebe.optimization.methods.model`; optional engines
live under `backends.verl`, `backends.megatron` and `backends.huggingface`.
Installing the base library does not install or qualify every trainer.

| Method | Inputs and semantics | Execution prerequisites / supported scope |
| --- | --- | --- |
| SFT | Authorized assistant-token supervision; optional sample selection | Explicit checkpoint/batch and selected trainer; text-only supported profiles are distinct from arbitrary multimodal training |
| GRPO | Complete on-policy groups, rewards, masks and native behavior logprobs | Matching rollout policy and trainer identities; native likelihood/group checks before updates |
| DPO | Preference pairs and matching reference-policy cache | Offline parquet data, adjacent cache metadata, matching reference identity and verl's admitted distributed launcher |
| CoDaPO | Group-relative update with token credit weighting | Selected GRPO-compatible backend; finite weighting and complete group/likelihood evidence |
| RewardFlow | Trajectory state/reward propagation and advantage configuration | Supported trajectory contracts and the explicitly selected engine integration; numerical helpers alone do not qualify a live backend |
| OPD | Explicit on-policy distillation configuration | Admitted student/teacher and execution profile; not an implicit teacher replacement for SFT |
| Self-HPO | Alternating harness, diagnosis and model-update phases | Phase-owned sampling/training/evaluation and a runtime adapter; no automatic benchmark or GPU allocation |

The [method reference](../reference/methods.md) identifies current Python owners.
Use backend-specific configuration resources and API operations; these names are
not all interchangeable values in the unified baseline CLI.

## Native training data

`SamplingPlan`, `TrainingSample`, `TokenTurn` and `TrainingBatch` live in
`alphahebe.optimization.lifecycle.contracts.sampling`. Bind checkpoint content,
tokenizer/template identity, task IDs, sample groups and requested sampling
settings. Capture original token IDs rather than re-tokenizing displayed text.
SFT can accept absent behavior logprobs where its contract allows; on-policy
consumers reject incomplete probability evidence. Validate the batch for the
chosen algorithm before training.

Diana owns native sampling/evaluation when selected. Apollo's optional adapter
receives completed native-runtime trajectories and caller-supplied scores; it does
not run tasks or grant training permission. See [integrations](integration.md).

## Engines and checkpoint handling

For verl, use the [independent pinned checkout](verl-installation.md), the
appropriate CUDA/Torch/runtime profile and the packaged Hydra recipe selected
through `alphahebe.api.training_config_resource`. Declare the trainer interpreter,
device allocation, data and output before launching. Megatron pretraining and
conversion have their own entrypoints and native dependencies.

Apple Silicon SFT is a separate optional route through
`alphahebe.api.run_apple_metal_sft`. It requires the `apple-metal-sft` dependency
profile, a compatible local model, MPS and an authorized batch. Its validation
does not establish CUDA/verl support or model quality.

Offline DPO consumes an explicit parquet file and a matching reference cache,
not just a directory. With a correctly configured DPO recipe and native profile,
the unified adapter requires the supported single-rank distributed invocation:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=1   scripts/run_baseline.py run --config dpo.yaml --output runs/dpo-001
```

This command starts training; a recipe, native prerequisites and resource
authorization are required. It is not an installation check. Unknown prior
dispatch must be reconciled, not silently retrained.

## Verify each stage

Validate data/group identity; execute the selected update; check actual parameter
changes and finite metrics; reload the exported checkpoint in a fresh consumer;
then measure baseline/candidate quality on the declared independent workload.
Keep rejected candidates distinct from the selected checkpoint. A successful
reload is not a performance improvement.

Definition-only test fixtures are not sampling or training CLIs. No current user
command runs a retired fixture to claim six samples or a generated evidence
report. Use the selected runtime's maintained API and
[validation requirements](../reference/validation.md); retain original raw
evidence privately.
