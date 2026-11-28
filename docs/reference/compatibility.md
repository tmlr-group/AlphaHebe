# Compatibility

**Public dependency qualification is pending.** The current 0.2 source manual
does not certify an installable public release. Use a supplied verified package
set; package names or version ranges alone do not identify a compatible build.

| Component | Required contract | What version numbers do not prove |
| --- | --- | --- |
| Hebe | Python >=3.10, package 0.2.0, API v1 | Native backend/platform qualification |
| Core foundation | Declared `>=0.1.2,<0.2` range and actual required APIs | Exact compatible identity/storage/generation semantics |
| Core CLI | Declared `>=0.2.2,<0.3`; loader must target `alphahebe.api` | Loader/API compatibility and exact wheel identity |
| Diana | The exact pin and source/wheel anchor in the [selected approval](../../alphahebe/integrations/diana/approval-20261128.json) | A matching 0.2.x version or same filename is insufficient |
| Apollo | Native-runtime API version 1 for trajectory projection; separate measured MCP environment for selected fixed-solver tools | Producer/service presence does not validate tokens, policy, authorization or native sandbox execution |
| verl | External clean Git checkout at `1876b06d0a3e4e71e06230be10af14492ca8a75b` | A copied directory or wheel does not satisfy the selected provenance check |
| Pi/OpenCode | Selected provider's pinned executable/SDK/image contract | Packaged API documentation does not install or qualify a harness |

## Release requirements

Publish resolvable source revisions, hashed wheels/source manifests, complete
dependency locks and tested platform profiles. Verify CLI/GUI loading through
`alphahebe.api`, Diana's pin/anchor and installed worker/resource identities
outside source trees.

Keep historical combinations and raw evidence privately. Changing repository URLs
does not make old commits publicly available; new builds require their own
validation. Registry publication and full history/privacy review are separate gates.

The current Diana approval is selected explicitly by `ACTIVE_APPROVAL` in
`integrations.diana.runtime.provenance`. It binds published Diana source
`93c79545d5b0e9e1be51d2c6d8f4bff468f43b19` to independently checked source and
wheel file maps. A missing, malformed or mismatched approval fails closed.
The historical `pin.json` and `provenance-anchor.json` remain byte-for-byte
unchanged; they are records of the prior environment, not an automatic fallback.
Changing the approval also changes Hebe's implementation identity. Historical
records remain readable, but continuation or replay requires the recorded
environment or an explicit new run, never relabeling old evidence.

## Platforms

Native processes/containers, networking, CUDA/verl, MPS, serving and distributed
training each require their own environment checks. Source tests do not qualify
these routes or another platform. See [validation scope](validation.md).
