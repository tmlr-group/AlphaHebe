# History and recovery

`RunRepository` owns versions, attempts, executions and promotion decisions.
`RunHistory` provides views and comparisons.

## Inspect

Use `alphahebe.api.RunRepository`, `RunHistory` and `inspect_run` with the original
repository path and run ID. `RunHistory.inspect` excludes content by default;
private payloads require the original authorization/token. Inspection dispatches no model.

## Export or restore

`export_artifact(repository, version_id, destination)` publishes a complete
payload and manifest to a **new destination**. Existing paths and competing writers
are rejected. The filesystem must support exclusive directory rename; unsupported
platforms fail. A sync error may follow a visible complete export: inspect before retrying.

`materialize_version`, `restore_version` and `fork_version` preserve payload
identity and history relationships. Provider materializers must round-trip exact
payloads; restoration does not authorize overwriting unrelated workspaces.
See [artifact contracts](../architecture/version-history.md).

## Resume

Supported optimizers accept `--resume` with the original output, configuration,
implementation/providers, private token, journals and workspaces. Reconcile pending
work first. TextGrad/SkillOpt's native bridge and `run_naive.sh` reject resume;
evaluation and training reruns are explicit linked operations.

Worker disappearance does not prove non-execution. Use durable receipts and the
operation owner to resolve unknown effects; never replace pending entries with
guessed success or diagnostic results.

## Replay and compatibility

Evaluation replay is a new linked execution using a retained artifact and frozen
envelope, distinct from reading history or continuing an optimizer. Changed
providers, tasks, model, skills, budgets or implementation may require a new run.

Supported JSON histories remain readable. Historical pickles and retired matched
checkpoints require their original environments; current launchers do not migrate
them or provide aliases for retired Python paths.
