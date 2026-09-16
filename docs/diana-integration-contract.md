# AlphaDiana integration contract (issue #14 coordination)

Status: proposed by the AlphaHebe side, 2026-09-16. Diana-side owners:
@zongze-lee @tsrigo @T1an-Cheng. Hebe integration lead: @CatWongCoi.
Hebe does not modify AlphaDiana; this document records what Hebe calls, what
the unified entrypoint expects, and the open decisions for the joint
end-to-end acceptance.

## What Hebe calls today (frozen)

The unified entrypoint (`scripts/run_baseline.py`, see `docs/baselines.md`)
executes through the pinned Diana submodule at commit `3bdbb662` via the
in-process worker boundary:

- `EvaluationEnvelope` → `alphahebe.integrations.diana.worker` → Diana
  `Runner` with the `pi` / `deepseek_harness` Podman harnesses and the three
  Hebe-owned benchmark plugins (`hle_verified`, `ale_bench`, `evox_problems`).
- Result contract consumed per execution: per-task records with
  `task_id`, `sample_index`, `score`, `correct`, `score_status`, token usage,
  plus a manifest naming `expected_task_ids` / `num_samples`; Hebe fails closed
  on identity or cardinality mismatch.
- Provenance: the worker verifies the imported `alphadiana` revision against
  `alphahebe/integrations/diana/pin.json` before every execution. Pin updates
  are deliberate, coordinated changes — never incidental.

## What Diana has published and Hebe has not yet integrated

Diana `main` (`fb35888`) ships `alphadiana/single_rollout.py` and
`configs/examples/single_rollout/` (Pi × HLE-Verified/ALE-Bench/EvoX plus
DeepSeek variants), documented in `docs/getting-started/single-rollout.md`.
It is not in the pinned revision and Hebe does not depend on it yet.

Hebe's plan, pending the joint decision below: keep the in-process envelope
path as the execution authority (it already provides isolation, replay and
provenance), and treat `single_rollout` as the Diana-side debugging/manual
driver. If the Diana counterparts want Hebe to call `single_rollout`
directly (subprocess mode), Hebe needs the pinned-revision update plus the
identity fields listed below in its compact result.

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
   generation, not re-tokenized answers. Until delivery, Hebe's SFT arm
   samples through the checkpoint-v1 harnesses, GRPO through the trainer's
   native single-turn token client, and the entrypoint says so.
4. **GRPO group collection**: complete groups with behavior logprobs, policy
   attestation, sample isolation, and execution against newly published
   policies (serve-updated-checkpoint lifecycle). Hebe defines the sampling
   plan; Diana executes it.
5. **Weight publication lifecycle**: publish an updated checkpoint, verify its
   identity at the endpoint, then dispatch the next sampling round; stale or
   mislabeled samples must be rejectable.

## Open decisions for the Diana counterparts

1. Which revision becomes the agreed integration pin (current `3bdbb662`
   versus a published commit including `single_rollout`), and when.
2. Whether SFT/GRPO trajectory capture lands through a new Pi-native training
   harness or by extending the existing checkpoint-v1 plugin contract.
3. ALE-Bench judge capacity expectations (Docker workers, session duration)
   for grouped sampling sizes used by GRPO.
4. EvoX train/test mode coverage: which problems support `test`-mode
   evaluators, so Hebe can freeze valid promotion splits.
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
