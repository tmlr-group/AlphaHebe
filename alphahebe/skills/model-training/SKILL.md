---
name: model-training
description: Diagnose authorized target-model observations, choose bounded SFT/GRPO recipes, and validate trained checkpoint repairs before independent promotion.
---

Optimize the target model's weights. The optimizer agent and target model remain
separate. Read the shared diagnosis guidance for evidence-backed hypotheses and
observable output checks; file proposal, GEPA sampling and component-file tools
are unavailable in this model branch.

1. Read state and evaluate baseline once. Read only exposed search evidence.
2. Record a diagnosis of an accepted measured parent. Cite its actual evidence
   references, explain the failure and form a falsifiable training hypothesis.
3. Declare at least one repair output expectation, plus preservation checks for
   working outputs when appropriate. Check outputs, never labels/input/guidance.
4. Choose a caller-bound recipe. SFT and GRPO are complete external capabilities:
   data selection, task sets, sampling, steps, learning rate and microbatches are
   fixed by that recipe. The controller separately binds runtime, GPU, timeouts,
   checkpoint storage and protected evaluation. You cannot override them.
5. Train and independently measure the returned checkpoint on the same authorized
   search tasks. Check actual repair/preservation results, not only the score.
6. If repair is required, inspect the unmet observations and choose a revision
   recipe. Revisions train from the failed checkpoint while retaining the original
   diagnosis and output expectations. Do not weaken checks to pass a candidate.
7. Finish with an accepted measured checkpoint or baseline. A rejected checkpoint
   cannot be selected, even when its aggregate score improved. Held-out promotion
   happens after this optimizer session returns and remains controller-owned.

Job count, cumulative requested update steps, search evaluations, tool calls and
repair attempts are bounded independently. No tool grants arbitrary commands,
filesystem access, model endpoints, GPU allocation or credentials. A checkpoint
is a candidate, not a promotion. Missing/failed/unknown execution is never zero.
This branch records dispatch intents, training receipts, candidates, observations,
checks and decisions; automatic interrupted training/session resume is unsupported.
Do not repeat an uncertain operation. A tool error ends the run for owner review.
