# Acceptance profiles

These declarative manifests name the existing check commands, interpreter matrix
and prerequisites. They do not install dependencies, choose a model or grant
permission to execute a live workload. Use the approved offline combination and
its frozen dependency inventories; there is no implicit registry fallback.

`mac.yaml` describes the full source matrix and separate installed-contract
qualification. Source-origin assertions retain their original purpose; the full
source suite is not labeled a full installed-wheel run. `linux.yaml` describes the
Linux qualification for the same candidate after the Mac matrix. Respect pytest
opt-ins and report every skip. Each wheel requires its own evidence; unexecuted
GPU, training, Codex, container, Pi and numeric profiles are not qualified.

Runtime defaults remain packaged beside their owners. Supply explicit experiment
configurations and seeds; acceptance manifests do not choose them. Constructed
source-test fixtures are not distributed runnable examples.
