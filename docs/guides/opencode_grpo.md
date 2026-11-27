> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# On-policy OpenCode GRPO

`VerlTrainingBackend(..., harness=ModelHarnessConfig("hebe_opencode", ...))`
uses the existing native Hebe/verl GRPO trainer, with Diana's real OpenCode
tool loop. Omitting `harness` preserves the existing single-turn live-token path.
Other configurable GRPO harnesses remain unsupported and fail explicitly.

```text
native actor → synchronize rollout weights
  → Diana expands complete task/sample groups
  → OpenCode ↔ private chat bridge ↔ synchronized native token client
             ↔ tools in fresh task Docker workspace
  → Diana scores each complete episode
  → exact per-call rows + episode/group/turn identities
  → native GRPO advantage once per episode → response-token broadcast
  → native actor update → checkpoint → next synchronized round
```

## Configuration and ownership

Use the same [OpenCode configuration](opencode_sft.md#configure) for the trainer
and independent `DianaModelEvaluator`. Their harness digests must match. The
neutral name `hebe_opencode` replaces unreleased `hebe_opencode_sft` everywhere;
old persisted bindings are not silently rewritten and must be recreated.

During GRPO, inference uses the trainer-owned live token client, **not** a second
checkpoint service. `inference_python`, `startup_timeout`, memory utilization and
library-path settings apply to the separate checkpoint evaluation/SFT service;
image, prompt, context, call and episode limits govern both execution paths.
The complete configuration remains recorded. Sampling temperature, output budget
and per-call seeds come exclusively from the immutable `SamplingPlan`.

The first implementation requires pinned vLLM 0.12.0 and its Hermes parser,
text-only non-thinking chat rendering, an already installed immutable Docker
image and one explicitly selected GPU. There is no arbitrary endpoint, remote
code loading, model download or host-execution fallback. Diana remains the sole
owner of task projection, agent execution and scoring; no Apollo agent loop or
replacement trainer is introduced. Plugin declarations alone do not establish
native-token or on-policy eligibility.

The first multi-turn trainer uses FP32 rollout and native FP32 FSDP compute,
SDPA actor attention and gradient checkpointing. vLLM explicitly uses FLEX
attention; automatic FP32 backend selection is not sufficient for parity.
The Ray runtime environment is retained and checksummed with the receipt.
Prefix caching is disabled. This correctness baseline
costs more memory and compute than reduced precision. The native actor
recomputes full contexts; every round must still pass the recorded 0.05 maximum
log-probability difference bound. This is a numerical rejection bound, not
bitwise equivalence or a guarantee that every model/context will pass it.
Checkpoint evaluation/SFT uses its separate BF16 service as documented there.

## Exact training semantics

- Each model call retains the prompt IDs actually sent to the native server,
  generated response IDs and their original behavior log probabilities. Tool
  parsing is only a transport projection; generated tool syntax remains a target.
- Each call becomes one training row, not a reconstructed cumulative sequence.
  Prior model turns and tool/environment observations remain prompt context and
  are not supervised again. Native EOS is required because the pinned token
  server otherwise folds stop and length termination into the same status.
- The episode reward appears only at the last trainable token of its final call.
  The existing native GRPO estimator receives **one outcome per episode**, grouped
  by task. Its result is then broadcast to that episode's per-call response masks.
  Unequal turn counts cannot change group means or standard deviations.
- Actor loss keeps native token-level weighting; this is not equal-episode loss
  weighting. Native PPO minibatches may perform several updates within one
  sampling round. The first multi-turn mode uses `micro_batch_size` rows per
  optimizer minibatch; `micro_batch_size=1` supports arbitrary complete turn counts.
  Nondivisible counts fail before update rather than padding or dropping rows.
- Policy publication is checked before/after sampling and in every captured
  episode. Checkpoint manifests bind each round; the next round uses the newly
  synchronized policy. No partial groups, stale samples, filtering by reward,
  automatic retries, context compaction or training resume are supported.

`sampling/step-N/batch.json` retains complete original episodes.
`sampling/step-N/identity.json` maps episode IDs, task groups, turn counts and
rewards. `numeric-step-N.npz` records real rows, masks, likelihoods, rewards and
advantages with `traj_uid` and `turn_index`, without pickle. Receipts/checkpoints
checksum the batch, identity and numerical records through the existing durable
model-training lifecycle; retain actual files, not just
their references. Raw tool traces remain in private Diana execution artifacts.
Private `native-calls/` also records original native outputs before tool parsing,
so a parser failure remains diagnosable. A dedicated worker lease lets the
collector and outer job reclaim only that worker's Docker controllers after
failure/cancellation; it never prunes global Docker state.
Finite, identity-validated numerical rows are retained even if the likelihood
gate rejects them; their presence is not proof of a successful actor update.
Only a completed training receipt establishes successful completion.

## Verification

```bash
CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_opencode_grpo.py \
  /absolute/new/run-directory --model /absolute/cached/Qwen3-checkpoint \
  --controller-image sha256:FULL_LOCAL_IMAGE_ID
```

This bounded smoke requires actual tool execution in every trajectory, two
on-policy rounds, nondegenerate real rewards, native episode-advantage parity,
exact token/mask/logprob conversion and changed model weights. Degenerate rewards
are a failed learning-signal check, never a reason to inject rewards or fabricate
samples. `--verify-only` rechecks retained evidence without rerunning training.
The toy task tests integration, not benchmark improvement or protected promotion.
Report the measured revision and runtime separately from unit-test coverage.
