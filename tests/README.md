# Test ownership and profiles

Pytest discovers three responsibility groups. Fixtures and profiles provide
their inputs and environment requirements.

| Directory | Authority exercised |
| --- | --- |
| `unit/` | Provider-independent algorithms, mutation, search, durable records and constructed workflow decisions |
| `contracts/` | Public exports, historical readers/imports, schemas, package resources, provenance, CI admission and dependency boundaries |
| `integration/` | Composed fixed/adaptive workflows, optional adapters, installed providers, local transports and explicitly opted-in native runtimes |
| `fixtures/` | Shared deterministic test inputs; these are not installed product resources |
| `profiles/` | Platform and workload acceptance configuration, preserving each profile's prerequisites and opt-ins |

`integration/workflows` contains both deterministic composition and real-provider
opt-ins. `integration/verl`, `megatron` and `diana` preserve distinct
training and capture routes. Diana cases follow the product's `runtime/`,
`models/`, `training/`, `serving/`, `optimization/`, `harnesses/` and
`benchmarks/` responsibilities. Unified baseline parsing and dispatch cases live
under `unit/experiments/`. The examples directory contains ALE-Bench, SkyDiscover
math optimization, `examples/terminal-bench/` and `examples/swe-bench/`.
Each task directory contains its method launchers. Existing math/ALE Meta-Harness
launchers default to the local-login `codex_remote` bridge;
`PROPOSER_KIND=codex` explicitly selects the API route.
Use the shell launchers for examples and the selected test profile for validation.

A provider directory is not permission to start a
model, container or training job. Each case retains its existing prerequisite
and skip condition; named profiles are in [profiles/](profiles/README.md).

Run affected tests, then the full applicable profile. For installed acceptance,
copy the exact candidate tests and examples outside the checkout and use only
hash-verified wheel providers. Isolated child interpreters must resolve the same
candidate; `PYTHONPATH` or a stale installed child package does not qualify it.

Keep original receipts and selectors intact. Report interpreter, dependency
inventory, provider identities, exact commands, counts and every skip reason.
Constructed fixtures do not establish real optimization, native isolation or
changed model weights.

Historical provider provenance tests use the private distribution's immutable
approval/pin/anchor originals and run in the internal installed profile. That
source-only historical module is excluded from public source cuts. Current
approval, drift/tamper and missing historical-selector refusal tests remain in
the public runtime profile. Public distributions retain independently mapped public approvals; ACTIVE_APPROVAL
selects the current provider, and recovery requires an explicit record selection.
Private historical originals stay excluded. Executing historical runs requires
their recorded original environment.
