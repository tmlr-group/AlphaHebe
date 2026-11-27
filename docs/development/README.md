# Develop and validate Hebe

Read the repository's [AGENTS.md](../../AGENTS.md), pinned [shared development
skills](../../SKILLS.md) and [ownership map](../architecture/ownership.md).
The [test map](../../tests/README.md) separates unit, contract and integration
checks; [profiles](../../tests/profiles/README.md) declare platform prerequisites
and opt-ins. Run the commands below from the repository root.

## Prepare a candidate

Use an isolated worktree and environment. Preserve existing checkouts, historical
inputs, environments and receipts. Install approved provider wheels for the
selected [package profile](../reference/package-profiles/README.md), then install
only the active Hebe checkout editable for source checks.

```bash
python -m pip install --no-deps -e .
python -m pip check
```

Child interpreters using `-I` must resolve the same installed source or candidate
wheel. Parent `PYTHONPATH` alone does not qualify them. A mismatched Diana pin or
missing optional provider is a prerequisite failure; keep admission checks intact.

## Test the affected behavior

Run focused contracts first, then the full applicable profile and static checks:

```bash
python -m pytest tests -q -ra
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
```

Use the selected profile's existing guards. Node/Pi checks need the selected
Node on `PATH` and their SDK opt-in. Native process/container and model checks
retain their own explicit prerequisites and bounded execution owners.

Record the candidate revision, interpreter, dependencies, provider origins,
source/wheel identities, exact commands, counts and every failure or skip reason.
Prose changes need diff, link and accuracy checks; instruction changes also need
workflow-scenario checks. These alone do not require runtime suites or wheel
installation. Linux/NVIDIA qualification remains distinct from Mac checks.

## Build and check installed artifacts

Build from a clean exact Git archive with the approved deterministic builder.
Verify resources, licenses, wheel/source member parity and installed RECORDs.
Run selected examples and provider contracts outside the source tree. Packaging
or provider changes also need provenance, source/wheel drift and relevant worker
identity/tamper-rejection checks. The six-artifact combination is a separate
release gate; an editable source pass does not replace it.

The [artifact guide](artifact-distribution.md),
[provider provenance](package-provenance.md),
[issue-69 contract](../architecture/issue-69-contracts.md) and
[validation ledger](issue-69-baseline.md) define the applicable boundaries.
Current package-profile references and historical approved combinations have
separate [owners](../reference/package-profiles/README.md); relocation does not
upgrade either profile's pins.

## Preserve history and deliver

Reading, reconciling or exporting history does not authorize optimizer
continuation. Keep old histories intact; changed implementation bindings refuse
execution. Missing acknowledgements, workers or leases do not prove that an
external effect did not occur. Canonical JSON remains readable; historical Python
pickles require their original approved environment. Path migration does not
reinterpret source hashes or grant provider access.

Bind validation to the final candidate and environment. Preserve user changes and
existing history, and publish or merge only within the task's authority. Do not
close an issue while its required stage/profile gates remain unresolved.
