# Inspect, export, restore and resume

`RunRepository` is the authoritative record of versions, attempts, executions and
promotion decisions. `RunHistory` supplies projections and comparisons. An export
manifest or checkpoint file is not a second history authority.

## Inspect existing records

Use `alphahebe.api.RunRepository`, `RunHistory` and `inspect_run`; select the
original repository path and run ID. `RunHistory.inspect` excludes content by
default. Access to private payloads/evidence requires the original authorization
and token where applicable. Read-only inspection does not run a model or repair
an unknown execution.

## Export or materialize an artifact

`export_artifact(repository, version_id, destination)` writes a portable payload
and manifest to a new destination. Existing files, directories and symlinks are
refused, including a competing writer claiming the destination during staging.
The filesystem must support the implementation's exclusive directory rename;
unsupported platforms fail rather than emulate an unsafe overwrite. A final sync
error can occur after a complete export becomes visible: inspect before retrying.

`materialize_version`, `restore_version` and `fork_version` preserve payload
identity and record their intended history relationships. A provider-specific
materializer must preserve the full payload in its round trip. Restoration is not
permission to overwrite arbitrary workspaces or silently change the selected
checkpoint. See [artifact/history contracts](../architecture/version-history.md).

## Continue an optimization

Only routes that support continuation accept `--resume`. Reuse the original run
directory, configuration, implementation/provider bindings, private token,
journals and required workspaces. Use the same generic runner with `--resume`
after reconciling pending work. TextGrad/SkillOpt's current native bridge rejects
resume. Fixed-harness `run_naive.sh` requires a fresh output and rejects resume.
Evaluation and training reruns are explicit linked operations, not a
universal `--resume` feature.

Do not edit pending entries into completed entries, copy diagnostic output over
a formal result, or rerun a request merely because its worker disappeared. An
unknown external effect may already have happened. Durable receipts and the
operation owner determine the next admissible action.

## Replay and compatibility

Replaying an evaluation binds the retained artifact and evaluator envelope to an
explicit linked execution. It is different from reading existing history and
different from continuing an optimizer. A changed provider, task set, model,
runtime skill, budget or implementation identity can require a new run.

Canonical JSON histories remain readable under their supported contracts. Old
Python pickles need their original approved environment; the package does not
install forwarding modules to reinterpret retired Python paths. Keep historical
environments and immutable outputs. The current shell launchers do not migrate
retired example-specific matched checkpoints.
