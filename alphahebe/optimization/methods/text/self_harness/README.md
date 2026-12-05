# Self-Harness prompt optimization

This method optimizes agent prompt instructions while keeping model weights, tools,
runtime, and official evaluators fixed. It calls the pinned upstream Self-Harness
functions from `qzzqzzb/Self-Harness` (`2720dbb3f52283684f4b85a1065d642df1779dd8`)
without mutating the upstream checkout:

- `self_harness_diagnosis.trace` and `self_harness_diagnosis.integrated`: optional
  per-trace causal diagnosis and cross-case failure clustering over training-split
  trajectories alone.
- `generate_multi_proposals`: sequential mechanism-diverse proposal generation
  (upstream default `route_count=4`) over literal-return prompt hooks
  (`build_system_prompt`, `build_bootstrap_instruction`, `build_execution_instruction`,
  `build_verification_instruction`, `build_failure_recovery_instruction`). Candidate
  Python surfaces are parsed with `ast.literal_eval` and are never executed.
- `run_acceptance_gate`: two-split regression gate (`expected_repeats=2`) requiring
  no drop on either `train` or `heldout` (mapped to search-owned `selection`) and at
  least one strict improvement.

## Key behaviors

- **Multi-round memory and global deduplication**: earlier rounds' train-only runtime
  and gate summaries are forwarded into `current_eval_observations` without exposing
  selection task IDs, and prompt digests are deduplicated across all rounds.
- **Nested-hook unwrapping**: normalizes proposer responses that mistakenly nest a
  Python `def build_*(): return '...'` function inside `candidate_values` before
  upstream `hooks.py` wraps the hook value.
- **Compatible multi-hook merge**: when two or more candidates pass the two-split gate
  in the same round on disjoint prompt hooks, their edits are merged, re-evaluated
  through the same metered trial interface, and promoted only if the merged candidate
  passes the gate without regressing below the best single accepted candidate.
- **Concurrent batch evaluation**: compose per-task `JournalEvidenceCollector` leaves
  under `TaskBatchCollector(..., max_workers=N)` with `CausalTraceFeedback` for
  thread-safe parallel task evaluation and deterministic leaf-level resume replay.
