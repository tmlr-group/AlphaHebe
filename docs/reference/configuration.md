# Configuration and budget ownership

Use `alphahebe.baseline-unified.v1` with `scripts/run_baseline.py`. The
[Quickstart](../guides/quickstart.md) points to the complete recipes embedded in
the distributed shell scripts. The generic CLI also accepts a caller-owned YAML
file; the shell launchers reject an external `--config` and accept `--set` instead.
The Python compiler and selected method/provider validators are authoritative.

| Section | Principal fields | Contract |
| --- | --- | --- |
| Identity | `schema`, `mode`, `method`, `output` | A resolved plan has a content-derived identity; changing settings can invalidate continuation |
| Target | `harness`, `runtime`, `image`, `model`, `config` | Explicit executable/container and solver binding; only fields admitted by that harness |
| Artifact | `kind`, `prompt`, `source`, `workflow` | Complete material of the selected kind; source workspace/entrypoint must be explicitly bound |
| Internal models | `reflection`, `proposer` | Method-selected model transport; authentication belongs to environment/configuration bindings, not raw evidence |
| Optimizer | `objective`, `engine`, method-specific options | Validated by the concrete method; no arbitrary replacement of scoring or mutable scope |
| Search | `iterations`, `max_trials` | Requested search work, subject to actual admission and termination |
| Measurement | `benchmark` or search/promotion envelopes | Frozen workload and evaluator identity; conflicting sample counts are rejected |
| Method budget | `solver_calls`, `target_measurements`, `reflection_calls`, `wall_seconds`, `output_tokens` | Supported prompt routes map these to the existing compute budget |
| Outer budget | `run_budget.search_measurements`, `promotion_measurements`, `reflection_calls`, `proposer_calls`, `wall_seconds` | Reservations/accounting for outer effects; method support determines applicable keys |
| Agent composition | `pipeline` or `campaign` | Exactly one owner; campaign limits belong to `campaign.budget` |
| Training | backend-specific data/checkpoint/trainer settings | Separate engine admission and native sampling requirements |

An output cap includes reasoning when the provider counts it as generated tokens;
it does not reserve a final-answer region. Solver per-call tokens, reflection
tokens, context size, tool timeout, episode timeout and the outer run deadline are
different controls. Raising one does not repair missing output in another stage.

An explicitly declared method `budgets.output_tokens` is a shared upper ceiling
for solver/reflection completions on supported native prompt routes. A reflection
transport's own declared limit is otherwise separate. `optimizer.reflection` and
`internal_models.reflection` are alternative authorities, not mergeable layers.

Method sampler/verifier counts are not every physical tool/model interaction
inside an episode. Full search trials exclude additional independent promotion.
Retries and unknown outcomes need their original durable records; a released
reservation is not proof that external work never happened.

`--set` values use YAML types. Duplicate YAML keys, unsupported fields and ambiguous
declared owners are errors. Avoid copying fields between methods just because
their names look similar. Resolve and inspect a plan before allocation.
