# Model learning

Algorithms and data semantics live in `alphahebe.optimization.methods.model`;
optional training engines live in `backends.verl`, `megatron` and `huggingface`.

| Method | Inputs and semantics | Execution prerequisites / supported scope |
| --- | --- | --- |
| SFT | Authorized assistant-token supervision; optional sample selection | Explicit checkpoint/batch and selected trainer; text-only supported profiles are distinct from arbitrary multimodal training |
| GRPO | Complete on-policy groups, rewards, masks and native behavior logprobs | Matching rollout policy and trainer identities; native likelihood/group checks before updates |
| DPO | Preference pairs and matching reference-policy cache | Offline parquet data, adjacent cache metadata, matching reference identity and verl's admitted distributed launcher |
| CoDaPO | Group-relative update with token credit weighting | Selected GRPO-compatible backend; finite weighting and complete group/likelihood evidence |
| RewardFlow | Trajectory state/reward propagation and advantage configuration | Supported trajectory contracts and the explicitly selected engine integration; numerical helpers alone do not qualify a live backend |
| OPD | Explicit on-policy distillation configuration | Admitted student/teacher and execution profile; not an implicit teacher replacement for SFT |
| Self-HPO | Alternating harness, diagnosis and model-update phases | Phase-owned sampling/training/evaluation and a runtime adapter; no automatic benchmark or GPU allocation |

See [method APIs](../reference/methods.md). Each route has its own configuration;
not every algorithm is a unified baseline CLI option.

## Native training data

Use `SamplingPlan`, `TrainingSample`, `TokenTurn` and `TrainingBatch` from
`alphahebe.optimization.lifecycle.contracts.sampling`. Bind checkpoint content,
tokenizer/template identity, tasks, groups and sampling settings. Capture original
token IDs rather than re-tokenizing text. Validate the batch for the chosen algorithm:
SFT may allow absent behavior logprobs; on-policy consumers require complete evidence.

Diana can provide native sampling/evaluation. Apollo projects completed trajectories
with caller-supplied scores; see [integrations](integration.md).

## Engines and checkpoints

- **verl:** use the [pinned checkout](verl-installation.md), matching CUDA/Torch
  profile and `alphahebe.api.training_config_resource` recipe. Declare the trainer
  interpreter, devices, data and output. Megatron has separate conversion/pretraining entrypoints.
- **Apple Silicon SFT:** `alphahebe.api.run_apple_metal_sft` requires the
  `apple-metal-sft` profile, a compatible local model, MPS and an authorized batch.
- **Offline DPO:** supply a parquet file, matching reference cache and configured
  DPO recipe. Its unified adapter requires single-rank distributed invocation:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=1   scripts/run_baseline.py run --config dpo.yaml --output runs/dpo-001
```

This command launches training and requires the native profile and allocated
resources. Reconcile any unknown prior dispatch before rerunning.

## Verification

Check batch identity, actual parameter changes and finite metrics; reload the
exported checkpoint in a fresh consumer, then independently compare quality.
Keep rejected exports distinct from the selected checkpoint. Reload success alone
does not show improvement. See [validation scope](../reference/validation.md).
