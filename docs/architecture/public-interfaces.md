# Public interfaces and execution boundaries

| Boundary | Current port | Contract |
| --- | --- | --- |
| Frontend → Hebe | `alphahebe.api` | `IMPROVEMENT_SERVICE_API_VERSION == 1`; operations load their canonical owners lazily |
| Core → Hebe | Core generation, identity, storage and owned-process APIs | A matching provider build; installed/source identities remain part of execution admission |
| Hebe → Diana | `integrations.diana.runtime` and selected models/harness/training adapters | Exact packaged pin/anchor, immutable evaluation envelope and complete evidence identity |
| Apollo → Hebe | `integrations.apollo.training.project_training_batch` | Completed native-runtime API v1 records, original tokens, caller scores and bound provenance |
| Lifecycle → engines | `backends.verl`, `megatron`, `huggingface` | Explicit optional native dependencies, data/checkpoints and bounded job ownership |

The [API catalog](../reference/public-api.md) lists application operations. The
[integration guide](../guides/integration.md) describes provider setup and data
requirements. A version string is not a substitute for an admitted artifact.

## Workspace and authority

Editable source is a declared artifact in an independent workspace. Protected
datasets, evaluators and credentials remain outside it. Source allowlists,
workflow mutable paths and checkpoint identity are enforced by their owners;
an optimizer may not change scoring or allocation policy as an artifact edit.

Native process ownership manages lifecycle and descendant cleanup. It does not
establish filesystem isolation or data access permission. Containers have their
own verified runtime/network/image requirements. The selected run must use the
same admitted providers in its workers as in its parent.

## Completion and publication

A model reply must satisfy its selected transport/answer contract. Truncation,
tool calls and reasoning text are not interchangeable with a completed final
artifact. An accepted proposal still needs measurement. `finish` is not
deployment, and a search score is not independent promotion.

Artifact export requires an unoccupied destination and exclusive directory
publication. macOS `RENAME_EXCL` or Linux `RENAME_NOREPLACE` support is required
by the current implementation; unsupported filesystems fail with `ENOTSUP`.
If the directory becomes visible before a final sync error, inspect/reconcile
before retrying. See [recovery](../guides/history-and-recovery.md).
