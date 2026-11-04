# Documentation index

## Current ownership and use

- [Install](../INSTALL.md), [develop](../DEVELOPMENT.md), [module map](../alphahebe/README.md),
  [ownership](architecture/ownership.md), [tests](../tests/README.md) and
  [examples](../examples/README.md).
- [Fixed recipes](../alphahebe/pipeline/README.md), [application service](improvement-service.md),
  [method guide](method-migration.md), [model learning](model_learning.md), and
  [baseline entrypoint](baselines.md).
- [Standalone SFT acceptance](development/standalone-sft-acceptance.md) provides the
  concrete Mac fixture preparation and separate Linux single-GPU handoff.
- [Integration boundaries](integration.md), [package provenance](package-provenance.md),
  [offline artifacts](artifact-distribution.md), [Diana contract](diana-integration-contract.md),
  [native harnesses](native-harness.md) and [measurement](measurement-agent.md).
- [Version history](alphahebe/version-history.md) and
  [search recovery](../alphahebe/optimizer/README.md). Read/reconcile and optimizer
  continuation have different admission rules.

## Refactor and migration evidence

[Issue-69 contracts](architecture/issue-69-contracts.md) freeze selected behavior
and acceptance targets; [its execution ledger](development/issue-69-baseline.md)
records completed slices and unresolved final-combination/Mac/GPU gates.
[Learning migration](learning-migration.md), [capability migration](migration.md)
and [prior migration records](migrations) retain their historical scope.

[Validation records](validation), `*-validation.md` and `refactor-626-validation.md`
are receipts for their stated revisions, environments and profiles. A later
package move or new provider pin does not relabel those historical results as
acceptance of the current combination. Follow current install/profile guidance;
retain the old inputs for reproduction and rollback. Mac readiness, server
provisioning readiness and completed Linux/NVIDIA acceptance are separate claims.
