# Acceptance profiles

These declarative manifests name the existing check commands, interpreter matrix
and prerequisites. They do not install dependencies, choose a model or grant
permission to execute a live workload. Use the approved offline combination and
its frozen dependency inventories; there is no implicit registry fallback.

`mac.yaml` describes the full source matrix and separate installed-contract
qualification. Source-origin assertions retain their original purpose; the full
source suite is not labeled a full installed-wheel run. `linux.yaml` describes the
separate server handoff after that exact Mac candidate passes. Existing pytest
opt-ins remain authoritative and each skip must be reported. Historical Linux
receipts do not qualify a structurally changed wheel. Explicitly deferred GPU,
training, Codex, container, ordinary Pi and numeric profiles stay unpassed.

Runtime defaults remain packaged beside their owners. Experiment data and seeds
remain under [comparison recipes](../../tests/fixtures/legacy_examples/comparison_recipes/README.md);
acceptance manifests do not duplicate them.
