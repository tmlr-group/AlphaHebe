# Candidate versions and performance history

RunRepository is the only authoritative candidate, measurement and selection
ledger. Content-addressed payloads retain complete version bytes; a score belongs
to its exact version and evaluation conditions, not to a mutable working folder.
A historical candidate may have zero, one or many executions.

Canonical registration failures stop the search session rather than falling
back to evaluation of an unregistered candidate. Legacy adapters can retain
single-parent versions through their existing materialization contract; merged
candidates require a multi-parent registration capability. Their canonical
candidate-history detail records also supply repair links to the unified view.

## One query and operator entry point

```bash
python -m alphahebe.runs /absolute/path/history history RUN_ID --content
python -m alphahebe.runs /absolute/path/history version VERSION_ID
python -m alphahebe.runs /absolute/path/history diff BEFORE_VERSION AFTER_VERSION
python -m alphahebe.runs /absolute/path/history measurements RUN_ID
python -m alphahebe.runs /absolute/path/history performance RUN_ID --scope SCOPE_ID
```

The joined history lists attempts (including rejected proposals), exact versions,
search-state/admission records, all executions, promotion decisions and artifact
selections. Valid proposals are registered before measurement in the normal
Workflow controller/agent path. A rejected malformed proposal has a canonical
attempt and request digest, not a fake executable version; its original tool
request remains in the private optimizer journal when configured.

The baseline is the first root version. Current means the last canonical artifact
choice, not a running service. Best is only the mean of complete verified
measurements in the explicitly requested scope. Scope binds the complete frozen
execution envelope except its dispatch label, including authority, model/runtime
configuration, ordered task occurrences, repeats and batch. It cannot attest a
remote service whose actual identity the caller never supplied. Failed, pending,
missing and protected observations remain visible and unranked, not zeros.
Performance defaults to maximizing the canonical score; pass
`--direction minimize` for an explicitly lower-is-better reporting objective.
This reporting choice does not change the optimizer's admission or promotion rule.
Do not compare differing repeat protocols or silently drop failed repetitions.

Protected scores and per-task evidence require the repository's existing token:
set it outside the command and put `--protected-token-env NAME` before the
subcommand. Tokens are never command-line values. Public queries do not grant
the optimizer access to final-evaluation labels.

```bash
python -m alphahebe.runs /absolute/path/history materialize VERSION_ID /absolute/path/new-copy
python -m alphahebe.runs /absolute/path/history restore RUN_ID OLD_VERSION /absolute/path/selected-copy \
  --expected-version CURRENT_VERSION --reason "return to retained code" --key switch-001
python -m alphahebe.runs /absolute/path/history fork OLD_VERSION NEW_RUN \
  --reason "start another search" --key branch-001
```

`select RUN_ID VERSION_ID --expected-version CURRENT_VERSION --reason TEXT --key KEY`
records an explicit artifact choice without changing files or evaluating anything.
Use `restore` when a managed materialized directory must change as well.
Both operations are operator actions, not proof of successful promotion.

The agent/controller identity now includes proposal registration protocol v1 and
agent-workflow v10. Start a new run rather than silently resuming older interrupted
journals under the changed protocol. Existing repository records and CAS payloads
remain readable; append-only selection events are an additive ledger operation.
Completed compatible replay reuses the original decision and must not overwrite a
later manual restoration.

## Export retained content

```python
from alphahebe.runs.restoration import materialize_version

materialize_version(repository, version_id, "/absolute/path/new-export")
```

For the canonical source-tree codec, this writes every retained regular file,
including Markdown Skills, and preserves 0644/0755 modes. Other codecs are
exported as exact `payload.bin` bytes unless the caller supplies a
`PayloadMaterializer` returning a mapping of relative paths to
`MaterializedFile(content, mode)`. Its `encode(files)` method must reconstruct
the original complete `ArtifactPayload`; a lossy or missing roundtrip is refused.
An opaque export is portable storage, not a
claim that an arbitrary harness can execute it.

The colocated `.alphahebe-version.json` is a checked projection of the canonical
version and file digests, not a parallel registry or editable current-version
pointer. Missing/corrupt CAS content, unsafe paths, symlinks, repository overlap,
and active Git-checkout destinations are rejected. Provider adapters must include
the complete intended artifact and preserve all result-affecting content.

## Restore a selected historical version

```python
from alphahebe.runs.restoration import restore_version

receipt = restore_version(
    repository,
    run_id=run_id,
    version_id=historical_version_id,
    destination="/absolute/path/selected-artifact",
    expected_previous_version_id=current_version_id,
    reason="return to the retained alternative",
    idempotency_key="operator-switch-001",
)
```

The destination must already be an unchanged materialization of the expected
version. This is an explicit artifact switch, not a deployment operation.
The operation locks the destination, verifies old and new complete content,
writes a durable intent, stages and verifies the replacement, then records a
canonical selection only after replacement succeeds. The old directory is kept
at the unique backup path named in the receipt. No previous backup is deleted.

Ordinary replacement or ledger failures roll back the directory and record a
failed switch without advancing the selected version. An identical completed
retry verifies the selected content and returns the original receipt without
moving files, running models or consuming evaluation budget. A failed key is not
silently rerun; inspect the failure and use a new key for an explicitly corrected
request. External edits or a later selection invalidate incompatible retries.

This is not a crash-atomic transaction spanning SQLite and the filesystem. If a
process dies between renames, the unique old backup and staged content survive
and the intent has no final receipt. Such unfinished operations fail closed on
retry and require explicit operator reconciliation; they are not guessed or
re-executed. The ledger and retained CAS history remain intact. Do not remove a
backup until the operation's state has been understood.

## Start a new optimization branch

```python
from alphahebe.runs.restoration import fork_version

root = fork_version(
    repository,
    historical_version_id,
    new_run_id="alternative-search",
    manifest={"objective": "configured by the caller"},
    reason="investigate the retained branch",
    idempotency_key="alternative-root",
)
```

A new root version keeps the exact original payload and records source run,
source version, digest and reason in the new run manifest and mutation record.
It does not invent a cross-run parent edge, copy old scores, rerun measurements
or modify the old run. Continue with this root through the ordinary configured
runner; this is a new search, not optimizer-checkpoint resume. Caller-owned
runtime, model, dataset and evaluator settings still need their usual validation.

## SkySynth adaptation boundary

The staging, content verification and retained-backup design was informed by
SkyDiscover/SkySynth commit
`0d932b690670a7e544388ad362e9876c8bd256a0`, particularly
[`checkpoint.py`](https://github.com/skydiscover-ai/skydiscover/blob/0d932b690670a7e544388ad362e9876c8bd256a0/skydiscover/synthesize/spec/checkpoint.py)
and
[`run.py`](https://github.com/skydiscover-ai/skydiscover/blob/0d932b690670a7e544388ad362e9876c8bd256a0/skydiscover/synthesize/spec/run.py).
That reference is Apache-2.0; this implementation independently composes Hebe's
existing CAS and repository contracts rather than importing or copying SkySynth
functions. It does not introduce SkySynth's Run layout, leaderboard, tests,
revalidation search, or best-lineage list as a second authority.
