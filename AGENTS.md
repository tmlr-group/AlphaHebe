# AlphaHebe

## Responsibilities and entry points

- **AlphaCore:** reusable generation, execution, environment/simulator, memory,
  storage and identity/access mechanisms; CLI/GUI/TUI and inference serving.
- **AlphaApollo:** agent task solving, reasoning/search/online checks, domain
  tools/prompts/workflows, task grants/approvals, execution records and recovery.
- **AlphaDiana:** dataset preparation/splits, benchmark protocols, baseline/harness
  integrations, evaluation scheduling/scoring/validity, evidence and reports.
- **AlphaHebe:** artifact/model optimization, training algorithms and sampling,
  budgeted candidate search/selection/promotion, lineage and durable history.

- Start task solving in Apollo, benchmark evaluation in Diana, and agent
  improvement in Hebe. Hebe may call Diana for evaluation; Diana may invoke Apollo
  as an evaluated subject. Core interfaces delegate to the application owner;
  downstream providers are optional for the selected method.
- Integrate baseline agents (Pi, OpenCode, DeepSeek Harness and domain agents) in
  Diana: registration, configuration, runtime adapters, invocation and evidence.
  Reuse upstream runtimes and Core mechanisms; Diana evaluates Apollo through its
  documented public execution APIs.
- Applications own configuration, prompts, runtime skills, policy, grants, memory
  contents/retention and operational records. Core's foundation stays independent
  of application providers. Diana's dataset SDK is usable without evaluation.

## Local rules

- Keep Hebe's methods, artifacts, search, control, evidence and runs provider-neutral;
  confine target-specific imports to integration boundaries.
- Use Diana's public ports and exact reviewed pin/trusted file anchor. An upgrade
  requires explicit authority, published upstream source and reviewed matching artifacts.
- Isolate source workspaces and protected evaluation inputs. Separate search feedback
  from independent promotion evidence; preserve immutable artifacts, their digests,
  lineage, replay identities and historical records.
- Put training algorithms/data semantics in `model_opt_methods` and optional engines
  in `backends/verl` or `backends/megatron`. Keep Apollo adaptation in `integrations/apollo`;
  only `integrations/apollo/runtime.py` may import `alphaapollo.native_runtime`.
- Keep Diana-backed sampling/evaluation and Apollo-native episode training separate
  and optional. Provider-neutral Hebe optimization and ordinary Diana-backed evaluation
  must not require Apollo or trainer dependencies.
- Put shared private primitives in `_internal/`. Use canonical imports without hidden
  forwarding modules, import hooks or `sys.modules` aliases. Preserve stable wire formats;
  read historical pickles in their original approved environment; retain implementation identity.

## Development workflow

Use [SKILLS.md](SKILLS.md) and the exact Core bundle pinned in `.agents/core-skills.json`.
Apply Hebe's policy, templates and existing task authorization; shared guidance does not
adopt Apollo policy, initialize runtime providers or authorize pin changes.
See [ownership](docs/architecture/ownership.md), [development](DEVELOPMENT.md) and
[test profiles](tests/README.md) for module boundaries, commands and environments.

## Validation and delivery

- Prose changes need diff, link and accuracy checks; instruction changes also need
  workflow-scenario checks. These alone do not require runtime suites or wheel installs.
- For runtime changes, run affected tests, then the full applicable profile and static
  checks in [DEVELOPMENT.md](DEVELOPMENT.md). Keep optional/native profiles distinct.
- For packaging/provider changes, verify actual installed wheels and exact provenance,
  including source/wheel drift and worker identity rejection where affected. Isolated
  child interpreters must resolve the same candidate and approved providers.
- Bind evidence to the final candidate and environment; report commands, results,
  failures and skips. Keep CI enabled and report it separately: CI completion is not a
  delivery gate and missing CI credentials do not waive applicable local checks.
- Preserve user changes and existing history; never force-push or rewrite history.
  Publish, merge, upgrade providers or start experiments only within the task's authority.
