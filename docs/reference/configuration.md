# Configuration and budgets

Use `alphahebe.baseline-unified.v1` with `scripts/run_baseline.py`.
[Shell recipes](../guides/quickstart.md) accept `--set`; file-based recipes use the
generic CLI's `--config`. The compiler and selected provider validators own validation.

| Section | Principal fields | Contract |
| --- | --- | --- |
| Identity | `schema`, `mode`, `method`, `output` | A resolved plan has a content-derived identity; changing settings can invalidate continuation |
| Target | `harness`, `runtime`, `image`, `model`, `config` | Explicit executable/container and solver binding; only fields admitted by that harness |
| Artifact | `kind`, `prompt`, `skill`, `source`, `workflow`, `edit_route`, `edit_scope` | Complete method-owned material; the route does not grant another method's edit scope |
| Internal models | `reflection`, `proposer` | Method-selected model transport; authentication belongs to environment/configuration bindings, not raw evidence |
| Optimizer | `objective`, `engine`, method-specific options | Validated by the concrete method; no arbitrary replacement of scoring or mutable scope |
| Search | `iterations`, `max_trials` | Requested search work, subject to actual admission and termination |
| Measurement | `benchmark` or search/promotion envelopes | Frozen workload and evaluator identity; conflicting sample counts are rejected |
| Same-task search | `measurement.search_only`, `measurement.solution_rounds`, `measurement.solution_start` | Meta-Harness with an explicit search envelope; math rounds are sequential solves with original scoring, not independent samples |
| Method budget | `solver_calls`, `target_measurements`, `reflection_calls`, `wall_seconds`, `output_tokens` | Supported prompt routes map these to the existing compute budget |
| Outer budget | `run_budget.search_measurements`, `promotion_measurements`, `reflection_calls`, `proposer_calls`, `wall_seconds` | Reservations/accounting for outer effects; method support determines applicable keys |
| Agent composition | `pipeline` or `campaign` | Exactly one owner; campaign limits belong to `campaign.budget` |
| Training | backend-specific data/checkpoint/trainer settings | Separate engine admission and native sampling requirements |

## Token and execution limits

- Output caps include reasoning when the provider counts it; no final-answer
  region is reserved. Solver tokens, reflection tokens, context, tool/episode
  timeouts and outer deadlines are separate controls.
- On supported native prompt routes, explicit `budgets.output_tokens` is a shared
  ceiling for solver/reflection completions. The reflection transport also has
  its own cap. `optimizer.reflection` and `internal_models.reflection` are
  alternative authorities, not merged layers.
- Method call counts do not count every physical interaction inside an episode.
  Search trials exclude independent promotion. Preserve retry/unknown-effect
  receipts; releasing a reservation does not prove non-execution.

`--set` values use YAML types. Duplicate keys, unsupported fields and conflicting
owners are errors. Inspect the resolved plan before allocation.

For same-task Meta-Harness, `measurement.search_only: true` disables independent
promotion selection. Math sets positive `measurement.solution_rounds` with one
explicit SkyDiscover math task and `num_samples: 1`, `task_retries: 0`.
Each trial then measures a sequential solution block; `search.iterations + 1` bounds
harness versions including the initial one. The report records actual solve
opportunities and original round evidence. Infrastructure failures never refill
the budget. ALE instead uses the pinned `ale_feedback` protocol and keeps its
private aggregates separate from public search. These paths use method-owned
trial/block limits and reject an incompatible outer `run_budget`.

## Local logged-in Codex proposer

`internal_models.proposer.kind: codex_remote` selects an authenticated loopback
SSH handoff. Bind `model`, `reasoning_effort`, `bridge_url`, `bridge_token_env`
(an environment-variable name), and `server_identity` (the frozen SHA-256).
The descriptor also binds `max_model_calls=32`, `output_tokens=65536`,
`output_budget_policy: observe_then_reject`, and `timeout_seconds`. Validation
checks these fields without connecting; execution verifies the live identity.
It accepts no model API key, login file, context override or compaction override.
The local process alone owns the login, runtime and allowance. Native token
usage is checked after each response; an over-budget candidate is rejected and
its actual excess remains recorded. This is distinct from the existing explicit
`codex` API provider's generation cap. See [setup, isolation and receipts](../guides/integration.md#local-codex-login-and-server-handoff).

The formal profile uses `model: gpt-6.1-terra`, `reasoning_effort: medium` and
`timeout_seconds: 300`. The local service keeps `max_attempts: 3`; that option is
not a remote-client setting or a service CLI flag. Native context/compaction
identity values are `null` to record inheritance, not to disable those controls.
Do not add `compact_at=98304`, `model_context_window=131072`, or a per-response
65,536-token generation limit to reproduce this profile. The 65,536 value is the
proposal's cumulative output allowance with the selected post-response stop rule.

The adapter also disables native request/stream retries and subagents, sets
approval policy to `never`, and applies its platform execution boundary (Seatbelt on macOS, Bubblewrap and
a private Unix broker socket on Linux/WSL). These controls
are supplied automatically, not through extra remote configuration keys. See the
[effective setting table](../guides/integration.md#codex-specific-settings) for
the exact child-process overrides and their owners.

For Linux/WSL, `serve_codex_proposer.py --codex-executable /absolute/native/codex`
selects the real ELF binary when the shell's `codex` command is a proxy wrapper.
Bubblewrap and `/usr/bin/python3` are local prerequisites. The native CLI package
and Code Mode host must remain intact. These local launch inputs and their
digests belong to the proposer host; do not add them to `internal_models.proposer`
on the solver host. Native login refresh acknowledgement is insufficient if the
resulting access token remains expired; the service then requires local sign-in.


For sequential SkyDiscover math measurements, `measurement.solution_start` selects
`original` (the default) or `best`. `original` starts each measured harness from
the pinned upstream program. `best` starts the next harness from the highest-scoring
valid solution found in this run's prior search blocks, together with its public
score/correctness feedback. Both policies retain the best program within each
block. Failed, invalid and worse submissions preserve the incumbent. Until a
valid solution exists, the task's original program remains the starting point.

Set `measurement.solution_rounds` to the number of sequential solves per harness.
The policy applies to GEPA, Meta-Harness, AFlow, SkillOpt and TextGrad through the
shared math executor. Harness parent selection remains method-specific. Promotion
measurements use fresh original-program blocks and never inherit search solutions.
The selected policy is bound into the resolved plan and evaluator identity, so
changing it requires a fresh run directory. Existing results retain their original
protocol. Example launchers accept `SOLUTION_START=best` or
`SOLUTION_START=original`; the per-task scripts expose their inner round count
through `SOLUTION_ROUNDS` or their embedded `solution_rounds` parameter.
