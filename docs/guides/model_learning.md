> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# SFT / GRPO model optimization

The current backend is owned by Hebe under `backends/verl`; AlphaApollo is
not required. See the [migration plan](../migrations/learning-migration.md) for ownership,
DPO/pretraining entry points and source disposition. Numerical GPU ledgers below
were recorded before this ownership migration; they are historical evidence,
not a numerical certification of the migrated implementation.

For agent-controlled diagnosis, bounded recipe selection, repair validation and
independent promotion, see [diagnosed model optimization](diagnosed-model-optimization.md).

For checkpoint-bound multi-turn tool trajectories, see
[OpenCode SFT](opencode_sft.md) and [on-policy OpenCode GRPO](opencode_grpo.md).
GRPO defaults to its existing single-turn path; an explicit OpenCode harness
enables complete multi-turn episodes with native episode-level advantage mapping.
An explicit `hebe_pi` harness uses the pinned Diana Pi container for native
multi-turn SFT or GRPO sampling. Hebe owns the trainer integration over pinned verl;
Diana owns the tool loop, token capture, grouping and training reward.

The native SFT and GRPO training paths and durable Diana evaluation lifecycle
have real offline smoke evidence and local regression/clean-install verification.
CI completion is not an acceptance requirement.

SFT now requires explicit harness configuration and trajectory selection; see
[Configurable SFT and selection](sft_selection.md) for the current API, migration,
data lineage and capability limits. The numerical ledger below describes the
earlier baseline implementation, not a substitute for testing these changes.

[CoDaPO](codapo.md) uses the same on-policy trainer and Diana sampling boundary.

## Apple Silicon SFT

The optional `apple-metal-sft` profile runs text-only, single-device SFT on
PyTorch MPS. `alphahebe.api.run_apple_metal_sft` accepts a
hash-bound `SFTDataset` and a verified local Hugging Face safetensors checkpoint.
The profile supports unsharded checkpoints up to 50 million tensor elements,
training batches up to 16 MiB, and optional `[rank, alpha]` LoRA with rank up to
64. It publishes a full safetensors checkpoint and a JSON receipt in a new
output directory. The pinned Torch build requires Python 3.11 or newer. This
profile was verified on Python 3.13.

A cancellation callback is checked before optimizer steps. On cancellation the
owned output directory retains the original request and batch plus optimizer,
model, and RNG state. Resume with the same request and `resume=True`. Keep the
output directory under the control of the training caller. Recovery uses the
most recent cooperative cancellation point.

With the profile and compatible Core, Apollo and Diana wheels installed, run
the [offline acceptance example](https://example.invalid/private-reference)
to generate a tiny model locally, train it, load both checkpoints through Core
for Apollo execution, and score the saved answers with Diana.

## Ownership

- AlphaHebe chooses algorithm, training tasks, group size, sampling settings,
  budgets and candidate model promotion.
- AlphaDiana executes all target harness sampling and scoring, including grouped
  GRPO sampling. Held-out promotion evaluation is separate from training rewards.
- Hebe owns the SFT/GRPO trainer integration and directly pins verl. Diana
  owns agent trajectories; native trainer rollout must not replace its sampling path.

## Current implementation surface

- `artifacts/model/checkpoint.py`: model/tokenizer/template content identities and
  serializable, relocatable manifests. All load files are checksummed; missing,
  extra, changed and symlinked files are rejected. Weight retention is external:
  exporting a manifest alone does not back up the weights.
- `lifecycle/contracts/sampling.py`: bounded sampling plans, native
  token turns and complete group validation. Both algorithms reject missing,
  duplicate or stale samples; GRPO additionally requires multiple samples and
  aligned behavior log probabilities.
- `integrations/diana/training/batch_sampling.py`: training-owned sampling envelopes and projection
  of explicitly token-native records. Ordinary text-only or quantized evaluation
  traces are rejected, not retroactively converted into native training tokens.
- Diana's existing isolated worker and native Runner/scorer are reused. Only
  generated tokens and training scores cross into training batches, not raw gold
  labels, scorer rationale or other protected fields from evaluation records.
- `integrations/diana/models/harness.py`: actual stateless text-only local model
  sampling with native tokens and temperature-softmax log probabilities. Diana
  dispatches groups; per-task/sample generators avoid shared random state.
- `integrations/bindings/huggingface.py`: verified full safetensors loading, without hub
  downloads, remote code, pickle weights, or implicit adapter merging.
- `backends/verl/offline/sft.py` and `sft_dataset.py`: a torchrun entry (one
  process per selected GPU) delegating to the native verl SFT trainer and its custom
  dataset hook. Native token
  boundaries/loss masks are retained, truncation is rejected. Native file-logger
  metrics establish each completed step.
- `backends/verl/on_policy/grpo.py`: isolated Ray job on explicitly selected GPUs and strict GRPO
  configuration. `grpo_runner.py` composes Hebe's stepwise trainer with native
  verl advantage/loss/update operations, exporting the actor checkpoint after every update.
- `integrations/diana/training/sampling.py`: the one-shot cancellable Diana
  worker owns task dispatch, independent samples and scoring.
- `backends/verl/rollouts/diana_collector.py`: supplies the synchronized trainer's token
  client and assembles the scored trajectories into verl rollout batches.
  Each next round verifies the previous checkpoint's durable manifest; native
  publication identity and content identity are both retained, not conflated.
- `model_opt_methods/grpo/evidence.py`: reject stale/mixed identities, missing
  likelihoods and invalid masks before actor update; retain pickle-free numeric
  captures for independent inspection.

Harnesses must explicitly implement the capture contract and attest the actual
loaded policy/tokenizer/sampling settings. Merely echoing requested identities is
not proof. The model evaluator verifies the reserved local checkpoint loader,
captured policy/plan, exact protected task set, and the committed model manifest.

Single-call text tasks terminate at EOS or their explicitly configured output
budget; captures distinguish `eos` from `token_budget`. A completed bounded call
is not a claim of answer correctness. OpenCode multi-turn episodes have a different
completion contract: every call requires native EOS and the CLI must finish with
a final answer after all tool interactions. Budget-truncated OpenCode calls are
rejected, not treated as complete episodes.

## Native sampling verification

Follow the [offline evaluator runbook](native-diana-evaluator.md) to prepare the
pinned Diana wheel, score a synthetic task and repeat a CPU capture.

The offline `tests/fixtures/tiny_checkpoint.py` smoke creates a tiny
Llama/tokenizer locally, then runs the real pinned Diana worker twice in fresh
processes. With torch 2.6.0 and transformers 4.51.1, the local run on 2026-09-09
produced 6 samples / 24 tokens, identical repeat tokens/rewards and maximum
captured-versus-recomputed log-probability error of 0. This proves sampling and
checkpoint loading, **not SFT/GRPO updates**. The script requires a new output
directory and optional model dependencies; it never downloads a pretrained model.

`examples/model_opt_methods/verify_sft.py` additionally completed two native Apollo
SFT updates on A800 with the exact pins below, torch 2.6.0+cu124, transformers
4.51.1, TensorDict 0.8.0 and torchdata 0.11.0. Native loss changed from 2.3224716
to 2.2663302; maximum actual parameter change was 0.0020014. Both checkpoints
loaded through fresh Diana processes on separate held-out tasks. Held-out scores
were both zero: this is execution/correctness evidence, not a quality improvement
claim. The first SFT adapter is a torchrun (multi-GPU capable), full-weight,
text-only self-SFT using an explicitly authorized token-native batch from its
bound base policy; optional LoRA adapters merge back into the full-weight
export on save. External teacher distillation and training resume are not
claimed.

## Native GRPO verification

`examples/model_opt_methods/verify_grpo.py /absolute/new/output` ran two real
sample/update rounds on one explicitly selected GPU. It creates a tiny local
Llama (166.78K parameters), two training tasks and 16 independent Diana samples
per task. There are no pretrained downloads or paid calls. The tested GRPO
environment used torch 2.9.0, transformers 4.57.6, vLLM 0.12.0, TensorDict 0.10.0
and torchdata 0.11.0; this is separate from the tested SFT environment above.

The earlier two-round numerical run on 2026-09-09 established:

- Nondegenerate rewards in every group and 32 nonzero advantage tokens each round.
- Native actor gradient norms 4.2150 and 5.5375; actual maximum parameter change
  0.00200136. Initial policy loss near zero is expected for group-centered
  advantages at unit probability ratio; it does not mean zero gradient.
- Exact agreement with native GRPO advantage and original token/mask boundaries.
- Maximum rollout-versus-recomputed old logprob error 1.2e-7. Reloading each
  actual checkpoint independently produced maximum error 0.00295 against the
  live actor, reflecting the tested inference/training precision difference.
- Round two used the actual round-one saved weights with a new native publication,
  unchanged tokenizer/template identity, then produced a different final checkpoint.

This proves numerical execution for the earlier single-turn adapter, not held-out
quality improvement or the later Pi path. The production
boundary rejects rollout/old-policy discrepancies above 0.05 log units; this is
an explicit rejection bound, not a bitwise equivalence claim. The default path
retains the earlier single-turn behavior; `hebe_pi` supports text-only multi-turn
tool samples and complete synchronous groups on explicitly selected GPUs. It
does not support partial or stale rollout, a KL/reference model, or training
resume; unsupported paths fail closed.

The entry point is `python -m alphahebe.backends.verl.on_policy.grpo request.json`;
the example writes a complete request and resolved configuration. Select an idle
GPU with `CUDA_VISIBLE_DEVICES` explicitly. It starts its own local Ray cluster,
never attaches to a user's cluster, and records its short socket/log directory
in `ray-runtime.json`. The smoke owns a bounded child process group. A production
job launcher is provided by `VerlTrainingBackend` below.

## Durable lifecycle

Completed training executions persist `ModelTrainingResult.cost` alongside the
checksummed receipt. `TrainingCost` uses the usual execution-cost keys, with
`null` for unavailable measurements instead of a fabricated zero. Existing v2
receipts without the additive `cost` field remain readable as unknown cost;
historical execution records are not rewritten.

The isolated training worker measures `wall_seconds` with a monotonic clock from job entry
through sampling, training, checkpoint validation and evidence preparation,
excluding parent process startup and receipt writing. `prompt_tokens`,
`completion_tokens` and `model_calls` sum actual recorded native calls: the full
source batch before SFT selection, or every GRPO sampling round. Each call's
context is counted again when resubmitted; all generated tokens count regardless
of supervision mask. These are observed sampling counts, not billed usage,
training forward/backward token counts, or a GPU-time/currency estimate.
`tool_calls` remains unknown because the canonical training batch does not attest
tool usage. Failed/cancelled jobs do not produce a completed cost receipt; their
partial costs remain unavailable. Protected evaluation costs remain separate.

The public model-learning path consists of:

- `lifecycle/contracts/training.py`: neutral training request, checkpoint steps and a
  checksummed training receipt. It imports no trainer, GPU or evaluator package.
- `lifecycle/model.py`: records baseline and training execution, commits candidate
  checkpoints with parent lineage, then applies the existing independent promotion
  gate. A failed or cancelled trainer never selects a candidate. Repeated calls
  with the same run identity refuse to train again; automatic resume is unsupported.
- `backends/verl/runtime/jobs.py` and `job_worker.py`: bounded optional Python
  process and private job composition. SFT data collection runs in Diana; GRPO
  uses the live Diana collector. The ordinary Hebe process need not install torch,
  Torch, Ray or verl. The explicit trainer Python must contain the pinned runtime.
- `integrations/diana/models/evaluation.py`: independently loads the actual model
  for final evaluation. Training task IDs must be disjoint from the protected
  task set. The public manifest stores evaluator/task digests, not hidden prompts
  or gold. Changes to the frozen training/evaluation binding fail closed.
- `runs/models.py`: exports both the immutable artifact payload and actual model
  files; loading a moved export verifies every file. Ordinary `export_artifact`
  remains a manifest-only export and does **not** back up external weights.
- Existing `runs/operations.py` inspection additionally rehashes external model
  files and reports missing/modified checkpoints as blocked. Inspecting large
  model histories therefore performs substantial disk reads.

History uses the existing RunRepository/CAS, not a second database. Training
executions have `authority: training`; protected evaluation executions and the
promotion decision remain separate records. A training receipt binds native
result/configuration, sampled data, implementation digests and model checkpoints.
Keep the job directory and checkpoint files: public hashes are not data backups.
Training resume remains explicitly unsupported even though native optimizer files
may exist. Linked evaluation replay runs the model again; it is not training resume
or a promise of bitwise-identical results on different hardware.

`examples/model_opt_methods/verify_lifecycle.py` is a complete executable recipe:

```bash
CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_lifecycle.py sft /absolute/new/sft-run
CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_lifecycle.py grpo /absolute/new/grpo-run
```

Use the matching isolated environment described above and an actually idle GPU.
The first backend launches an isolated process on the same host; controller,
trainer and evaluator must share access to the retained checkpoint/job paths.
It does not automatically submit SSH, Slurm or remote-service jobs.
The example creates local tiny weights; it is not a pretrained-model downloader.
The general Python entry is:

```python
from alphahebe.optimization.lifecycle.model import ModelOptimizationController
from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.integrations.diana.models.evaluation import DianaModelEvaluator
from alphahebe.runs import RunRepository
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest

# baseline: captured ModelCheckpoint; plan: SamplingPlan bound to that checkpoint.
# training_envelope and heldout_envelope: separately authorized EvaluationEnvelope.
repository = RunRepository("runs/history")
trainer = VerlTrainingBackend(
    "/absolute/training-venv/bin/python", "runs/private-jobs", training_envelope,
    gpu="0", timeout_seconds=1800,
)
evaluator = DianaModelEvaluator(
    repository, "runs/private-evaluation", heldout_envelope,
    task_ids=("heldout-task",), max_new_tokens=128, seed=41,
)
request = ModelTrainingRequest(
    "grpo", baseline, plan, total_steps=2, learning_rate=1e-5,
    micro_batch_size=2, max_prompt_tokens=512,
)
result = ModelOptimizationController(repository, trainer, evaluator).run("run-001", request)
```

For a Conda-based trainer, pass its required `library_path` explicitly; never
modify global loader settings. Only the selected GPU and a restricted environment
enter the worker; ambient credentials and PYTHONPATH are not inherited.
For a memory-constrained multi-GPU run, set
`training.allocator_strategy: expandable_segments` in the experiment YAML (or
pass `allocator_strategy="expandable_segments"` to `VerlTrainingBackend`).
This records the choice in training identity and sets only
`PYTORCH_ALLOC_CONF=expandable_segments:True` for the owned worker. The default
does not set a PyTorch allocator override.

To inspect or export a committed version:

```bash
python -m alphahebe.runs /absolute/run/history inspect model-smoke
```

```python
from alphahebe.runs.models import export_model, load_exported_model
export_model(repository, result.candidate_versions[-1].version_id, "exports/model-v1")
checkpoint = load_exported_model("exports/model-v1")  # independently verifies all weights
```

For linked replay, supply the original private evaluator specification (the example
writes `private-evaluation-spec.json`) and retain its exact source/runtime binding:

```bash
python -m alphahebe.integrations.diana.models.evaluation \
  /absolute/run/history /absolute/run/private-evaluation-spec.json \
  /absolute/run/private-replay EXECUTION_ID replay-001
```

This creates a new execution linked to the original and never rewrites its evidence
or promotion decision. A different evaluator binding, modified/missing checkpoint,
or reused replay key is refused. Maintain private-directory permissions for
evaluation specifications and outputs; never commit them or model weights to Git.

Both full lifecycle smokes passed on 2026-09-09: actual parameter changes were
about 0.0020014; independent comparison retained the baseline on a tie; exported
model reload and linked candidate evaluation replay completed in new processes.
These results are correctness evidence, not a claim of improved held-out quality.

### Baseline implementation verification ledger

The implementation at `ec06f68a6cc78793a1e90aaf074e899c9676f914` passed the following
checks. Later documentation-only commits do not change the measured runtime.
The installed Hebe `.py`/`.json` implementation digest was identical locally and
on the training host:
`f0a6019a3d307fba10de0518adfede8894260c235b015d71834eb96edb3a547a`.

| Check | Observed result |
| --- | --- |
| Full regression, including optional methods | 465 passed, zero skips |
| Clean noneditable wheel, model contracts/controller/history tests | 93 passed |
| Core/model interface imports in that clean environment | No torch, Ray, Apollo, verl or Diana installed |
| SFT full lifecycle, `sft-lifecycle-02` | Two updates; loss 2.3157692 → 2.2592897; maximum weight change 0.0020013582 |
| GRPO full lifecycle, `grpo-lifecycle-03` | Two sample/update rounds; maximum weight change 0.0020013554; native advantages and token masks agree exactly |
| Independent checkpoint-vs-live GRPO log probabilities | Maximum absolute errors 0.00200558 / 0.00294852 across the two rounds |
| Both lifecycle runs | Baseline retained on a tie; **trained candidate** exported/reloaded and its Diana evaluation replayed in fresh processes |
| Cleanup | Owned training processes exited and selected GPU memory returned to its pre-test idle level |

The real-run directories retain job requests, sampled batches, native metrics,
checkpoints, checksummed receipts and the durable history. They are private local
artifacts, not committed weights or publicly downloadable benchmark results.
The example commands above reproduce the procedure in the documented environments;
they do not promise bitwise equivalence on a different hardware/software stack.

The isolated test setup installs standalone Hebe **noneditable**, then Apollo,
its verl and Diana **editable with `editable_mode=compat`**. Verified imports put
standalone Hebe in its venv site-packages and both trainers in their exact source
checkouts. The test venv reuses existing torch read-only; a venv-local TensorDict
override leaves the parent environment unchanged. This Conda base required its
own `lib` directory in the training process's `LD_LIBRARY_PATH` for TensorDict;
do not change a user's global library configuration.

## Optional dependency policy

Hebe pins official verl v0.9.1 commit
`1876b06d0a3e4e71e06230be10af14492ca8a75b`. Only training needs that
[external engine checkout](verl-installation.md); it is installed outside the
Hebe source tree, with no source submodule in Hebe.

Install the pinned engine's declared native dependencies in an isolated trainer
environment, then install this Hebe build and pinned Diana. The actual imported
verl checkout must match the packaged pin and be clean. No Apollo checkout,
package, namespace or configuration resource is needed. Ordinary Hebe installation
and Diana evaluation remain free
of Torch, Ray, verl and Megatron requirements.

The existing native CUDA profile is documented in [baselines](baselines.md).
The first migration's local CPU converter/objective tests use a separate test
environment; they do not certify that full native CUDA profile. Source, YAML and
JSON changes all affect Hebe implementation identity. New backend bindings use
provider `verl`, so old Apollo-bound search histories cannot silently resume.

Offline DPO dispatch lives under `alphahebe.backends.verl.offline.off_policy`. Its
method objective and reference-data contract live in `model_opt_methods.dpo`;
verl dataset/collation and trainer allocation live in `backends.verl`. The
old `integrations.verl` leaves are removed in 0.2. The packaged
`dpo` recipe moves to `alphahebe.backends.verl.configs`, so existing Core CLI
configuration lookup stays supported. Reference-cache production still uses the
existing explicit preprocessing command. Reference metadata v3 binds local full-safetensors checkpoint
content through the existing Hebe checkpoint manifest; same-path weight changes
invalidate the cache. Remote references require an explicit immutable revision
and record revision identity rather than claiming local content attestation.
Validated v2 caches need rebuilding. Model/data paths are explicit caller inputs,
and truncation defaults to `error`.

Megatron pretraining and converters live under
`alphahebe.backends.megatron`; old integration-module exports are removed in 0.2.
See its package README for native installation
and explicit corpus/model/converter arguments. It has no verl dependency and is
not a `SamplingPlan` SFT/GRPO job. Checkpoint conversion remains an explicit
operation; training does not accept an ignored export flag.

## Required completion evidence

Real SFT must update weights and reload its checkpoint through Diana. Real GRPO
must perform multiple sample/update rounds, use updated policy weights for the
next Diana group, and agree with the pinned trainer's group/mask/loss semantics.
Both paths need durable model lineage, independent promotion, failure cleanup,
new-process reload/replay, full regression tests and documented runnable examples.
CI completion is not a gate; self-tests on the final commit are required.

### Native precision selection

Checkpoint-bound Pi and DeepSeek harnesses accept `inference_dtype: float32`
(default: `bfloat16`). For GRPO this also selects FP32 actor parameters/reductions,
SDPA on the actor, and FLEX attention with TF32 disabled on the owned vLLM server.
SFT still uses its separate trainer precision; the field selects its sampling and
independent evaluation server precision. The resolved harness configuration is
part of execution/replay identity. Likelihood checks remain mandatory at 0.05.
FP32 is a precision-validation profile for supported dense models; the Qwen3.5
Gated DeltaNet Triton inference kernel requires BF16 and cannot use this profile.
FP32 native GRPO requires full-parameter training: the supported vLLM LoRA
kernels require FP16/BF16 inputs. This combination is rejected before launching
the actor/rollout workers. SFT may still train LoRA and serve its merged export.
Do not infer target-35B or benchmark acceptance from a smaller dense-model smoke.

For the target-35B FP32 logprob discrepancy, see the
[issue #31 numerical investigation](../validation/issue-31-a800-20261013/README.md).
It includes frozen-token replay and an expert-routing counterfactual; these
diagnostics do not enable a new training profile or relax the numerical gate.

### Experimental native rollout route replay

The [issue #31 acceptance report](../validation/issue-31-route-replay-20261015/README.md)
records the tested Qwen3.6 FP32 / vLLM 0.19.1 / FSDP2 / A800 TP2 profile,
two real GRPO rounds, signed PPO clipping analysis, and independent promotion
evaluation. Its [verified configuration](../validation/issue-31-route-replay-20261015/verified-config.yaml)
uses the default baseline entrypoint with replay explicitly enabled. This is a
route-conditioned training path; ordinary routing still fails the numerical
gate in the retained controls. Other precisions, TP layouts and engine versions
are not certified by that result.

The default baseline entry point accepts `training.replay_rollout_routes: true`
for the native Qwen3.5/3.6 FP32 full-parameter GRPO investigation. This opt-in
currently requires vLLM 0.19.1 and `gdn_prefill_backend: torch`; unsupported
precision/backend combinations are rejected. The default remains disabled.

The live vLLM generation records the top-eight expert IDs for all 40 MoE layers.
Each private route artifact is bound to the exact Diana task, sample, model call,
tokens, log probabilities and weight publication, with a SHA-256 digest. The
actor replays those choices during logprob recomputation, the training forward,
and gradient-checkpoint recomputation. Router probabilities and expert weights
remain differentiable. Each subsequent rollout records fresh choices from the
updated policy; expert selection is not fixed across training rounds.

`integrations/diana/serving/route_capture.py` contains the scoped vLLM 0.19.1 hybrid KV
route-buffer correction. `backends/verl/engines/replay_engine.py` uses verl's
explicit engine extension point. Neither changes the pinned upstream checkouts.
Token/call evidence and the differentiable replay operation live in
`backends/verl/_internal/`.

The private numeric captures retain both replayed and ordinary actor logprobs
against the same rollout. The 0.05 gate applies to the replayed, route-conditioned
probability, while the ordinary actor control shows any remaining natural-routing
disagreement. Per-rank audit files check coverage of all 40 layers, including
backward recomputation. Captured routes or passing unit tests alone do not establish
a successful GRPO update: acceptance also requires actual parameter changes and a
fresh rollout after weight synchronization.

Container-based EvoX evaluators run through Podman. Hebe retains the pinned
benchmark's image recipe, evaluator, output parser and train/test mode; it changes
only the container transport and records the evaluator image ID. The scoring
container has no network or source-workspace mount. Podman must be available on
the training worker's `PATH`. Validate actual benchmark scoring before a costly
GRPO run: identical infrastructure-failure rewards produce zero advantages and
cannot demonstrate a useful parameter update, even when logprob parity passes.
