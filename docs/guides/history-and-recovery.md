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

### Automatic public Meta-Harness recovery

The formal math and ALE examples support the original output directory directly:

```bash
OUTPUT=/absolute/original-run PYTHON=/qualified/environment/bin/python \
  bash examples/ale_bench/run_meta_harness.sh validate --recover
OUTPUT=/absolute/original-run PYTHON=/qualified/environment/bin/python \
  bash examples/ale_bench/run_meta_harness.sh run --recover
```

These still call `scripts/run_baseline.py`. Recovery reads the saved execution
composition and checks its digest against the original journal. It preserves
the original model, task, seed, artifact scope, image, solver/proposer budgets
and provider. Today's example defaults and `--set` values are not applied to
the old run. A different approved Diana version is selected only explicitly
from the original verified runtime and a matching shipped approval; the actual
installed package must match every recorded identity and trusted file digest.
`HEBE_DIANA_RECOVERY_APPROVAL` carries that selected packaged approval to isolated
workers. Ordinary launches retain the current default approval.

Known terminal proposal failures consume their original iteration. Their saved
receipt is read without opening another allowance. A returned failed public
candidate stays unscored and consumes its slot; a thrown or unresolved dispatch
still stops. Math continuation supports later blocks, retains every completed
round, and starts only unconsumed slots from the best valid retained program.
Linked executions and code-transition records preserve the old evidence.
No failure is converted into a passing score or a replenished budget.

For unattended work, `scripts/supervise_baseline.py --config /absolute/task.json`
can run inside the existing host-owned task unit. The JSON contains `task`,
`example`, `output`, `status`, `logs`, and optional bounded `max_retries` and
`retry_delay_seconds`. It invokes the same Bash example, inspects current nested
worker errors, retains each attempt, and retries recognized runtime faults.
Identity/unknown-effect guards and authentication errors stop for diagnosis.
Successful solver work, rather than process startup, establishes recovery.
Prompt/provider setting changes still need their separate explicit transition.

## Replay and compatibility

Evaluation replay is a new linked execution using a retained artifact and frozen
envelope, distinct from reading history or continuing an optimizer. Changed
providers, tasks, model, skills, budgets or implementation may require a new run.

Read JSON histories through the supported schema. Pickles and resumable
checkpoints require their recorded implementation and environment; launchers do
not convert checkpoints between incompatible run formats.


## Historical provider environments

Public distributions carry only the selected, independently mapped Diana approval.
Internal historical approval files, pin and anchor originals stay unchanged in
the private source and original runtime distributions; their repository URLs and
commits are never relabeled for public release.

To resume or replay a historical run, restore its recorded Hebe and Diana source
or wheel versions, original approval files, dependency lock, private permissions
and model/tool configuration in the original environment. Use its matching
launcher and output directory. The recovery selector chooses only an approval
already present in that original environment; it does not install or authorize
a missing provider. A missing historical record in a public wheel is a refusal,
not permission to copy trust records or use the current default. Reading/exporting
supported history remains separate from executing or continuing that run.
