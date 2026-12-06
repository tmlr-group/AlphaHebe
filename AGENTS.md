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
- For changes involving upstream repositories, re-check their current default-branch
  heads, update applicable exact dependency pins and deployment bindings together,
  and verify installed commit identities. Preserve frozen active environments;
  deploy upgrades through an explicitly recorded safe transition.
- Isolate source workspaces and protected evaluation inputs. Separate search feedback
  from independent promotion evidence; preserve immutable artifacts, their digests,
  lineage, replay identities and historical records.
- Put training algorithms/data semantics in `optimization/methods/model` and optional engines
  in `backends/verl` or `backends/megatron`. Keep Diana-backed sampling and evaluation
  optional. Keep provider-neutral optimization and ordinary Diana evaluation free of
  Apollo and trainer dependencies. Apollo trajectory projection and the separately
  selected fixed-solver tool provider are explicit optional integrations; their
  presence does not grant execution authority.
- Put shared private primitives in `_internal/`. Use canonical imports without hidden
  forwarding modules, import hooks or `sys.modules` aliases. Preserve stable wire formats;
  read historical pickles in their original approved environment; retain implementation identity.

## Development workflow

Prepare and review release candidates only in the private development repository.
The public repository receives finalized, privacy-audited source, immutable tags
and release assets. Do not create public preparation branches or draft preparation
PRs. Verify the permanent release tag and assets before deleting corresponding
public preparation branches. See the [release publication workflow](docs/development/publishing-docs.md#release-preparation-and-publication).

Create and merge development PRs against `main`, including fixes first prepared
on a release branch.

Use [SKILLS.md](SKILLS.md) and the local skill bundle under `.agents/skills/`
(also exposed to Claude Code via `.claude/skills`). Apply Hebe's policy,
templates and existing task authorization; shared guidance does not adopt
Apollo policy, initialize runtime providers or authorize pin changes.
See [ownership](docs/architecture/ownership.md), [development](docs/development/README.md) and
[test profiles](tests/README.md) for module boundaries, commands and environments.

## Validation and delivery

- Prose changes need diff, link and accuracy checks; instruction changes also need
  workflow-scenario checks. These alone do not require runtime suites or wheel installs.
- For runtime changes, run affected tests, then the full applicable profile and static
  checks in [DEVELOPMENT.md](docs/development/README.md). Keep optional/native profiles distinct.
- For packaging/provider changes, verify actual installed wheels and exact provenance,
  including source/wheel drift and worker identity rejection where affected. Isolated
  child interpreters must resolve the same candidate and approved providers.
- Bind evidence to the final candidate and environment. Run the applicable local
  checks and report commands, results, failures and skips.
- Preserve user changes and existing history; never force-push or rewrite history.
  Publish, merge, upgrade providers or start experiments only within the task's authority.
