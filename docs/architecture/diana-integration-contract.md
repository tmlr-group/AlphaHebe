# AlphaDiana integration contract (issue #14 coordination)

> Historical coordination record: the proposed contracts and revisions below describe the 2026-09-16 integration discussion. Current package installation and verified execution are documented in [provider integration](../guides/integration.md) and [package provenance](../development/package-provenance.md); the old submodule paths are not current installation requirements.

Status: proposed by the AlphaHebe side, 2026-09-16; Diana-side work split
confirmed 2026-09-16 on the issue (integration counterpart @tsrigo;
evaluation trust and operational examples @T1an-Cheng; entrypoint, contract
approval and Diana-side acceptance @zongze-lee). Hebe integration lead:
@CatWongCoi. Hebe does not modify AlphaDiana; this document records what
Hebe calls, what the unified entrypoint expects, and the open decisions for
the joint end-to-end acceptance.

## What Hebe calls today (frozen)

The unified entrypoint (`scripts/run_baseline.py`, see `docs/guides/baselines.md`)
executes through the pinned Diana submodule at commit `3bdbb662` via the
in-process worker boundary:

- `EvaluationEnvelope` → `alphahebe.integrations.diana.runtime.worker` → Diana
  `Runner` with the `pi` / `deepseek_harness` Podman harnesses and the three
  Diana-owned benchmark providers (`hle_verified`, `ale_bench`, `evox_problems`).
- Result contract consumed per execution: per-task records with
  `task_id`, `sample_index`, `score`, `correct`, `score_status`, token usage,
  plus a manifest naming `expected_task_ids` / `num_samples`; Hebe fails closed
  on identity or cardinality mismatch.
- Provenance: the worker verifies the imported `alphadiana` revision against
  `alphahebe/integrations/diana/pin.json` before every execution. Pin updates
  are deliberate, coordinated changes — never incidental.

## Diana integration status

Diana `main` (`fb35888`) ships `alphadiana/single_rollout.py` and
`configs/examples/single_rollout/` (Pi × HLE-Verified/ALE-Bench/EvoX plus
DeepSeek variants), documented in `docs/getting-started/single-rollout.md`.
The Diana side has run real single-task smokes for all six combinations on
an A100 host (one judge run reached the official ALE judge end to end) and
confirmed the failure-classification and endpoint prerequisites below.

Workstream A (native Pi training capture) is delivered for review in
alphadiana PR #91, pinned here at `88096fb` (branch
`feat/issue14-training-sampling`, not yet merged): native-token Pi SFT/GRPO capture with assistant masks,
identity checks, behavior logprobs, policy attestation, contract fixtures
and runnable capture examples, validated against the real rootless-Podman
image (full suite 55 passed) including a complete two-sample GRPO group,
plus a passing AlphaHebe `project_training_batch` interoperability smoke
(`alphahebe.training-batch.v2`). Hebe pins that exact PR commit in the
gitlink and `pin.json` and accepts `training.harness: hebe_pi` without a CLI
change. A later Diana merge requires a deliberate pin update and revalidation.

Evaluation-trust counterpart (2026-09-17): alphadiana PR #92 classifies
evaluation records *after* the Hebe scorer returns — `INTERNAL_ERROR` maps to
`verifier_error` with null score/correct (never a reward), `COMPILATION_ERROR`
stays a measured candidate failure with the configured failure score, and
`single_rollout` consumers must require `score_status == "valid_scored"`
before treating a reward as valid. The 2026-09-18 review correction keeps
evaluator-returned textual candidate verdicts as finite low scores
(`correct=False`, `candidate_error` retained) while machinery sentinels,
wrapper protocol errors, non-finite results and cleanup failures stay
unscored. Hebe's scorer-side guard — no reward
without an accepted case, `judge_result` preserved in `score_metadata` —
stays as defense in depth, per the seam agreed on issue #14. Pin-update
obligation: once the pin moves past PR #92, Hebe's reward consumers must
check `score_status`; the check is intentionally absent today because pin
`3bdbb662` predates the field.

Hebe's plan, pending the joint decision below: keep the in-process envelope
path as the execution authority (it already provides isolation, replay and
provenance), and treat `single_rollout` as the Diana-side debugging/manual
driver. If the Diana counterparts want Hebe to call `single_rollout`
directly (subprocess mode), Hebe needs the pinned-revision update plus the
identity fields listed below in its compact result.

Feedback already actioned by Hebe from the 2026-09-16 review: the ALE-Bench
public reward no longer scores any result without an accepted case —
COMPILATION_ERROR/INTERNAL_ERROR results, which upstream zeroes wholesale,
and all-other-non-AC results, whose absolute score is an empty sum (an
unmeasured absolute score of 0 previously mapped to the maximum reward
under the minimize transform); the endpoint prerequisites (vLLM tool-call
flags, DeepSeek `reasoning_effort: high` versus Qwen chat templates) are
documented in `docs/guides/baselines.md`; the EvoX single-file-problem scope is
documented in `docs/guides/benchmarks.md`.

## Requested contract additions (per issue #14)

1. **Identity on every rollout result**: execution/attempt id, task/sample id,
   actual agent + harness version, model/tokenizer/chat-template identity,
   evaluator identity. `single_rollout`'s result currently carries
   `run_id`/`task_id`/`agent{name,version}`; token-native model identity and
   evaluator identity are missing.
2. **Failure separation**: distinguish candidate errors/low scores from
   serving, infrastructure and evaluator failures; invalid evaluation
   evidence must not become a negative training reward. Diana's
   `score_status` vocabulary is a good base; Hebe maps it to its
   complete/failed evidence statuses.
3. **Training-capable Pi sampling** (SFT): actual per-call input/output token
   IDs, assistant masks, termination/completeness, model/tokenizer/chat
   template identities through the Pi serving path — captured from real
   generation, not re-tokenized answers. Hebe's `hebe_pi` adapter binds this
   capture to a checkpoint-owned or trainer-synchronized policy endpoint.
4. **GRPO group collection**: complete groups with behavior logprobs, policy
   attestation, sample isolation, and execution against newly published
   policies (serve-updated-checkpoint lifecycle). Hebe defines the sampling
   plan; Diana executes it.
5. **Weight publication lifecycle**: publish an updated checkpoint, verify its
   identity at the endpoint, then dispatch the next sampling round; stale or
   mislabeled samples must be rejectable.

## Open decisions for the Diana counterparts

1. Whether and when to advance the pinned PR #91 commit after its merge;
   any change requires exact provenance and integration revalidation.
2. ~~Whether SFT/GRPO trajectory capture lands through a new Pi-native
   training harness or by extending the existing checkpoint-v1 plugin
   contract.~~ Answered by PR #91: a Pi-native capture path projecting the
   `metadata["hebe_training"]` contract Hebe already consumes.
3. ALE-Bench judge capacity expectations (Docker workers, session duration)
   for grouped sampling sizes used by GRPO.
4. EvoX train/test mode coverage: which problems support `test`-mode
   evaluators, so Hebe can freeze valid promotion splits. Answered
   2026-09-18, negative for the validated problems: the SkyDiscover Python
   backend documents `mode` as ignored
   (`skydiscover/evaluation/evaluator.py:101-109`, covering `circle_packing`)
   and `third_autocorr_ineq`'s `evaluate.sh:5` ignores the argument — neither
   provides a train/test split, and no other problem is certified. An
   independent EvoX promotion protocol (problem pair, alternate seeds, or an
   approved evaluator change) is an integration/experimental-design decision
   for the counterparts; until one is approved, Hebe marks every EvoX
   promotion as confirmatory only.
5. The HLE-Verified development/training protocol (if any) approved for
   optimization arms; until then Hebe rejects those combinations.

## Joint acceptance mapping (from issue #14)

| Scenario | Hebe entrypoint | Diana expectation |
|---|---|---|
| Evaluation | `--algorithm none` | one scored rollout set per frozen envelope |
| GEPA / Meta-Harness | `--algorithm gepa/meta_harness` | candidate execution + scores per search/promotion authority |
| SFT | `--algorithm sft` (checkpoint-v1 sampling today) | trajectories with native token capture; exported checkpoint reevaluated |
| GRPO | `--algorithm grpo` (native token-client sampling today) | complete groups with behavior logprobs; V1 sampled after V0 update |
| Recovery | `--resume` (optimization arms) | durable records reconcile; no double execution |
