# Documentation

- [Architecture](architecture/ownership.md): runtime owners, dependency direction,
  public compatibility and [issue-69 contracts](architecture/issue-69-contracts.md).
  [Lifecycle-bound strategy skills](architecture/lifecycle-strategy-skills.md)
  is a proposed catalog, method decomposition and staged-loading implementation
  plan; it is not an implemented runtime/configuration API.
  The [five-method adoption plan](architecture/five-method-adoption-plan.md)
  specifies the initial decomposition, AlphaDiana integration with Pi/OpenCode/
  DeepSeek targets, and single-problem improvement gates before further adoption.
- [Guides](guides): methods, fixed/adaptive workflows, integration and user recipes.
  Start with [the application service](guides/improvement-service.md),
  [baselines](guides/baselines.md) or [model learning](guides/model_learning.md).
- [Development](../DEVELOPMENT.md): source checks, independent wheel qualification,
  [offline distribution](development/artifact-distribution.md) and
  [provenance](development/package-provenance.md).
- [Migrations](migrations): [whole-repository path map](migrations/repository-layout.json),
  [compatibility decisions](migrations/repository-layout.md) and prior migrations.
- [Validation](validation): revision-bound receipts and platform limitations,
  including [server acceptance](validation/refactor/server-acceptance-20261105.md).
- [Archive](archive): superseded design and handoff material retained for context.

[Installation](../INSTALL.md), [tests](../tests/README.md),
[examples](../examples/README.md) and [acceptance profiles](../configs/acceptance)
are the current navigation entries. A historical receipt is evidence only for
its recorded source, dependencies and environment. Relocating it does not qualify
the current combination or change its unresolved/deferred acceptance scope.

The [0.2 canonical-only migration](migrations/canonical-only-0.2.md) documents removed Python/CLI paths and historical-record handling.
