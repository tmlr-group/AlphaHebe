# Develop and validate Hebe

Read [AGENTS.md](../../AGENTS.md), [SKILLS.md](../../SKILLS.md), the
[ownership map](../architecture/ownership.md) and [test profiles](../../tests/README.md).
Use an isolated checkout and environment for a candidate. Preserve other work,
historical runs and original evidence.

The test commands below require the matching full source checkout. Distributions
include contributor guidance but do not ship the executable test suite or its
fixtures; installing a wheel or unpacking an sdist is not that source setup.

## Prepare the selected environment

Provision a verified provider set and ordinary dependencies for the profile
first. [Public dependency qualification is pending](../reference/compatibility.md);
a maintainer-supplied development environment is not a public release. Install
only the active Hebe candidate editable for source checks:

```bash
python -m pip install --no-deps -e .
python -m pip check
python -m pytest tests -q -ra
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
```

Children launched with `-I` must resolve the same candidate and admitted providers;
parent `PYTHONPATH` alone is insufficient. Missing providers, Node/Pi SDKs,
containers, native dependencies and devices are prerequisites to report, not
permission to weaken admission or present an optional skip as success.

## Select evidence for the change

For prose, check links, command/API accuracy and publication surfaces. Instruction
changes also need workflow-scenario checks. Runtime changes need affected tests,
the full applicable profile and static checks. Keep optional/native profiles
distinct. Packaging/provider changes require actual installed artifacts,
source/wheel/resource parity and the affected provider/worker identity checks.

Build from an exact clean source revision with the selected release builder.
Record interpreter/dependencies, source/manifest/wheel identities, commands,
counts, failures and skip reasons. Execute installation checks outside the source
tree. A source pass does not qualify a final multi-package release or GPU run.

## Preserve contracts

Keep shared logic provider-neutral and optional imports at their owner boundary.
Use canonical Python imports without forwarding aliases. Keep stable wire formats
and original implementation identities. Pickles use their recorded
environment. Read/reconcile/export is distinct from optimizer continuation.
Unknown external effects require durable owner evidence before retry.

Use normal commits and authorized PR/merge routes; do not rewrite shared history
or bypass server protections. After integration, validate the actual merged SHA.
Close only the acceptance scope that has been completed. Prose cleanup does not
authorize provider upgrades, experiments or public publication of retained data.

See [documentation publication](publishing-docs.md) for the documentation-specific
allowlist and resource-preservation requirements.

## Qualify a new Diana runtime

Keep earlier approval files, `pin.json` and `provenance-anchor.json` unchanged.
After selecting an explicitly authorized, published Diana commit, build its
wheel with the combination's exact builder. From a full Hebe source checkout,
freeze a new candidate record:

```bash
python scripts/freeze_diana_approval.py \
  --source /path/to/clean/alphadiana \
  --wheel /path/to/canonical/alphadiana-0.2.4-py3-none-any.whl \
  --commit 93c79545d5b0e9e1be51d2c6d8f4bff468f43b19 \
  --output /new/path/approval.json
```

The tool checks the independent Git blobs and wheel RECORD and refuses to
overwrite its output. Generating a record is not qualification. Review the
new packaged approval and the explicit `ACTIVE_APPROVAL` change together;
verify source and isolated wheel admission, parent/worker agreement, drift and
tamper rejection, separate search/promotion authority, historical reading and
replay refusal after identity changes. Run the full applicable local profile.
Only then register the exact built Hebe wheel in a separately named combination
manifest and registry descriptor. The manifest describes already fixed source
commits and artifacts; it is not embedded in the wheel it identifies.

An approved offline combination does not imply public artifact publication or
qualification of Linux/CUDA, container isolation, model quality or training.
