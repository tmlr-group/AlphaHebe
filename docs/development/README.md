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
Do not add forwarding modules for retired Python paths. Keep stable wire formats
and original implementation identities. Historical pickles use their original
environment. Read/reconcile/export is distinct from optimizer continuation.
Unknown external effects require durable owner evidence before retry.

Use normal commits and authorized PR/merge routes; do not rewrite shared history
or bypass server protections. After integration, validate the actual merged SHA.
Close only the acceptance scope that has been completed. Prose cleanup does not
authorize provider upgrades, experiments or public publication of retained data.

See [documentation publication](publishing-docs.md) for the documentation-specific
allowlist and resource-preservation requirements.
