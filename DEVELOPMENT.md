# Develop and validate Hebe

Read [AGENTS.md](AGENTS.md) and its exact pinned [shared skills](SKILLS.md).
Use an isolated worktree and new environment for each candidate combination.
Keep historical environments, original checkouts, baseline inputs and failed
receipts unchanged. The original untracked Diana checkout is preserved data,
not a provider installation or source-search path.

[The ownership map](docs/architecture/ownership.md) identifies runtime owners and
canonical runtime/resource paths and the 0.2 removal decisions. [The test map](tests/README.md) groups
checks under `unit/`, `contracts/` and `integration/`. Historical selectors are
mapped in `docs/migrations/repository-layout.json`; test names, parameters and
opt-in requirements remain intact. Prior receipts retain their original paths.

Provision ordinary dependencies from the selected profile and install approved
provider wheels first. Install only the active Hebe checkout editable for source
checks. Child interpreters using `-I` must see that same installed source or the
exact candidate wheel: setting parent `PYTHONPATH` alone does not qualify them.
A mismatched Diana pin or absent optional provider is a profile prerequisite
failure, not permission to bypass admission.

```bash
python -m pip install --no-deps -e .
python -m pip check
python -m pytest tests -q -ra
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
```

Run affected contracts first, then the full applicable profile. Record interpreter,
ordinary dependency inventory, provider origins, exact source/manifest/wheel
identities, command, counts and each skip reason. Node/Pi transport tests need the
selected Node on `PATH` and their explicit SDK opt-in; lack of that local setup
must not be described as a GPU-only limitation. Native process/container and
model gates retain their own opt-ins and bounded owners.

Build wheels from a clean exact Git archive with the approved deterministic
builder. Verify required resources, licenses, wheel/source member parity and
installed RECORDs. Execute selected examples and provider contracts outside the
source tree. The six-artifact combination is a separate release gate; an editable
source pass or an import test does not replace it. See the [artifact guide](docs/development/artifact-distribution.md),
[issue-69 contract](docs/architecture/issue-69-contracts.md) and
[validation ledger](docs/development/issue-69-baseline.md).

Read/reconcile/export and optimizer continuation are different operations.
Keep old histories intact; a changed implementation binding refuses execution.
No missing acknowledgement, disappeared worker or lease release proves that an
external effect did not occur. Old module aliases are removed in 0.2. Historical pickles require their original
approved environment. Canonical JSON histories remain readable; no path migration
reinterprets old code hashes or grants extra provider access.

Report hosted CI separately under Hebe's own policy. Acceptance requires actual
local/final-artifact evidence, and Linux/NVIDIA qualification remains distinct
from Mac readiness. Do not close the issue while required stage/profile gates
remain unresolved.
