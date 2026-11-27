# AlphaHebe documentation

This manual describes current 0.2 interfaces and their prerequisites. Read
[distribution and compatibility status](reference/compatibility.md) first: a
qualified public dependency combination is still pending.

## Use Hebe

- [Installation](guides/installation.md) and [Quickstart](guides/quickstart.md)
- [Unified configuration](guides/baselines.md) and [configuration reference](reference/configuration.md)
- [Text optimization](guides/text-optimization.md): GEPA, ComBEE, TextGrad, SkillOpt, Meta-Harness and AFlow
- [Agent decisions, diagnosis and mutation](guides/agent-driven-optimization.md)
- [Strategy features](guides/strategy-features.md), [text-edit policy](guides/text-edit-policy.md) and [training rationale](guides/training-rationale.md)
- [Model learning](guides/model_learning.md): SFT, GRPO, DPO, CoDaPO, RewardFlow, OPD and Self-HPO
- [Integrations](guides/integration.md): Diana, Pi, OpenCode and Apollo
- [Benchmark launchers](guides/benchmarks.md) and [external verl installation](guides/verl-installation.md)
- [History, recovery and replay](guides/history-and-recovery.md)

## Understand the implementation

- [RSI lifecycle and responsibilities](architecture/ownership.md)
- [Artifacts, versions and durable history](architecture/version-history.md)
- [Public interfaces and execution boundaries](architecture/public-interfaces.md)
- [API reference](reference/public-api.md), [method reference](reference/methods.md),
  [compatibility](reference/compatibility.md) and [validation scope](reference/validation.md)

## Develop and release

- [Development and testing](development/README.md)
- [Documentation publication](development/publishing-docs.md)
- [Release notes](release-notes.md)

The public manual excludes internal plans, historical experiment handoffs and raw
validation evidence. Published verification summaries state their scope and
limitations; they do not replace the original immutable evidence.
