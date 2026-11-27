# Interfaces and execution boundaries

| Boundary | Current port | Contract |
| --- | --- | --- |
| Frontend → Hebe | `alphahebe.api` | `IMPROVEMENT_SERVICE_API_VERSION == 1`; operations load their canonical owners lazily |
| Core → Hebe | Core generation, identity, storage and owned-process APIs | A matching provider build; installed/source identities remain part of execution admission |
| Hebe → Diana | `integrations.diana.runtime` and selected models/harness/training adapters | Exact packaged pin/anchor, immutable evaluation envelope and complete evidence identity |
| Apollo → Hebe | `integrations.apollo.training.project_training_batch` | Completed native-runtime API v1 records, original tokens, caller scores and bound provenance |
| Lifecycle → engines | `backends.verl`, `megatron`, `huggingface` | Explicit optional native dependencies, data/checkpoints and bounded job ownership |

See [API operations](../reference/public-api.md) and [provider setup](../guides/integration.md).

## Workspace and authority

Keep editable source in an independent workspace and protected data, evaluators
and credentials outside it. Artifact edits cannot change scoring or allocation
policy. Workers must use the same admitted providers as their parent.

Native process ownership manages lifecycle and cleanup, not filesystem isolation.
Containers require qualified images, networking and runtime profiles.

## Completion and export

A final artifact must satisfy its answer contract and be measured. Truncation,
tool calls and reasoning alone do not qualify. Search selection and `finish` are
separate from independent promotion and deployment.

Export requires a new destination and macOS `RENAME_EXCL` or Linux
`RENAME_NOREPLACE`; unsupported filesystems fail with `ENOTSUP`. A final sync error
may occur after publication: inspect before retrying. See [recovery](../guides/history-and-recovery.md).
