# Test ownership and profiles

Pytest discovers the existing `tests/` tree. Path names retained from earlier
public surfaces are deliberate compatibility selectors, not runtime ownership.
The canonical map is [architecture/ownership](../docs/architecture/ownership.md).

| Test area | Authority exercised |
| --- | --- |
| `contracts/` | Exact old/new imports, pickle/module identity, cold optional boundaries, resource paths and service API |
| `alphahebe/artifacts`, `control`, `evidence`, `runs` | Neutral mutation permissions, measured decisions, provenance, atomic records and history |
| `alphahebe/workflows` | Actual owned numeric processes, publication/loading, duplicate refusal and adaptive composition |
| `alphahebe/pipeline` | Existing fixed recipe, recovery and native/source compatibility cases; canonical owner is `workflows.fixed` |
| `alphahebe/improver` | Existing admission/accounting, sessions and Pi transport; canonical owners are control/workflows/search |
| `alphahebe/methods`, `search`, `optimizer` | Algorithm/search contracts and exact optional method compatibility |
| `integrations/verl`, `integrations/megatron` | Canonical backend behavior through both supported import surfaces |
| `integrations/diana`, `evox_native` | Optional evaluation/native capture, protected boundaries and selected real harness opt-ins |
| `integrations/apollo` | Separately versioned native execution/training integration |
| `integrations/pi` | Pinned Node/SDK protocol, identity, permissions and lifecycle |

Run focused selections from the current source, then the full applicable
interpreter/dependency profile. Freeze source bytes while a gate runs. For final
installation, archive tests from the exact candidate and import only verified
wheel providers; isolated child interpreters must use that same installation.
Do not call a source test with a stale installed child provider a candidate pass.

A test's actual skip condition determines its category. Optional numerical
packages, Node/SDK opt-ins, native process/container setup, real model execution
and GPU training are separate requirements. Fixtures establish contracts; they
do not establish real optimization, isolation or changed weights. Retain original
failures and disclose profile differences instead of turning them into exclusions.
See [development](../DEVELOPMENT.md) and the
[issue ledger](../docs/development/issue-69-baseline.md) for measured scope.
