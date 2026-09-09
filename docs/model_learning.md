# SFT / GRPO integration — work in progress

This feature branch is not yet a runnable training release. Contract tests or
initializing the training submodule do not establish numerical SFT/GRPO support.

## Ownership

- AlphaHebe chooses algorithm, training tasks, group size, sampling settings,
  budgets and candidate model promotion.
- AlphaDiana executes all target harness sampling and scoring, including grouped
  GRPO sampling. Held-out promotion evaluation is separate from training rewards.
- AlphaApollo provides the actual SFT/GRPO trainer and its pinned verl. Its native
  agent trajectory collector must not replace Diana's sampling path.

## Current implementation surface

- `artifacts/model/checkpoint.py`: model/tokenizer/template content identities and
  serializable, relocatable manifests. All load files are checksummed; missing,
  extra, changed and symlinked files are rejected. Weight retention is external:
  exporting a manifest alone does not back up the weights.
- `search/model/sampling.py`: bounded sampling plans, native
  token turns and complete group validation. Both algorithms reject missing,
  duplicate or stale samples; GRPO additionally requires multiple samples and
  aligned behavior log probabilities.
- `integrations/diana/sampling.py`: training-owned sampling envelopes and projection
  of explicitly token-native records. Ordinary text-only or quantized evaluation
  traces are rejected, not retroactively converted into native training tokens.
- Diana's existing isolated worker and native Runner/scorer are reused. Only
  generated tokens and training scores cross into training batches, not raw gold
  labels, scorer rationale or other protected fields from evaluation records.
- `integrations/diana/model_harness.py`: actual stateless text-only local model
  sampling with native tokens and temperature-softmax log probabilities. Diana
  dispatches groups; per-task/sample generators avoid shared random state.
- `integrations/huggingface.py`: verified full safetensors loading, without hub
  downloads, remote code, pickle weights, or implicit adapter merging.
- `integrations/apollo/sft.py` and `sft_dataset.py`: a single-GPU torchrun entry
  delegating to Apollo's SFT trainer and its custom dataset hook. Native token
  boundaries/loss masks are retained, truncation is rejected. Native file-logger
  metrics establish each completed step. This is not yet a complete optimization
  release: GRPO and durable model promotion remain pending.

Harnesses must explicitly implement the capture contract and attest the actual
loaded policy/tokenizer/sampling settings. Merely echoing requested identities is
not proof. The GRPO collector/update path, durable model promotion and full
end-to-end validation are still pending.

## Native sampling verification

The offline `examples/model_learning/verify_sampling.py` smoke creates a tiny
Llama/tokenizer locally, then runs the real pinned Diana worker twice in fresh
processes. With torch 2.6.0 and transformers 4.51.1, the local run on 2026-09-09
produced 6 samples / 24 tokens, identical repeat tokens/rewards and maximum
captured-versus-recomputed log-probability error of 0. This proves sampling and
checkpoint loading, **not SFT/GRPO updates**. The script requires a new output
directory and optional model dependencies; it never downloads a pretrained model.

`examples/model_learning/verify_sft.py` additionally completed two native Apollo
SFT updates on A800 with the exact pins below, torch 2.6.0+cu124, transformers
4.51.1, TensorDict 0.8.0 and torchdata 0.11.0. Native loss changed from 2.3224716
to 2.2663302; maximum actual parameter change was 0.0020014. Both checkpoints
loaded through fresh Diana processes on separate held-out tasks. Held-out scores
were both zero: this is execution/correctness evidence, not a quality improvement
claim. The first SFT adapter is single-GPU, full-weight, text-only self-SFT using
an explicitly authorized token-native batch from its bound base policy; external
teacher distillation, adapters and training resume are not claimed.

The isolated test setup installs standalone Hebe **noneditable**, then Apollo,
its verl and Diana **editable with `editable_mode=compat`**. Verified imports put
standalone Hebe in its venv site-packages and both trainers in their exact source
checkouts. The test venv reuses existing torch read-only; a venv-local TensorDict
override leaves the parent environment unchanged. This Conda base required its
own `lib` directory in the training process's `LD_LIBRARY_PATH` for TensorDict;
do not change a user's global library configuration.

## Optional dependency policy

Apollo is pinned at `6d1be0e1fe3b5235b10554b0ab2ad5fef06e8aae`; its own verl gitlink
is `74cebc50d424d91a0de967291cf070907c05a47b`. Initialize the optional training
source with `git submodule update --init --recursive alphaapollo` only when needed.
Ordinary Hebe installation and Diana CI initialize only `alphadiana` and do not
require private Apollo checkout permission or a second independent verl pin.

Training must use an isolated environment with verified import origins. In
particular, the pinned Apollo distribution also contains its older `alphahebe`
package: do not install its wheel over the standalone Hebe installation. The
training bootstrap must prove that it runs standalone Hebe, pinned Apollo and
pinned verl without replacing user packages or changing upstream code.

## Required completion evidence

Real SFT must update weights and reload its checkpoint through Diana. Real GRPO
must perform multiple sample/update rounds, use updated policy weights for the
next Diana group, and agree with the pinned trainer's group/mask/loss semantics.
Both paths need durable model lineage, independent promotion, failure cleanup,
new-process reload/replay, full regression tests and documented runnable examples.
CI completion is not a gate; self-tests on the final commit are required.
