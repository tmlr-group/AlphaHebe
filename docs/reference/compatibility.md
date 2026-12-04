# Compatibility

AlphaHebe pins its first-party dependencies to the published source commits
listed below. Installation and runtime qualification apply only to the tested
artifacts and profiles. See [installation](../guides/installation.md).

| Component | Required contract | What version numbers do not prove |
| --- | --- | --- |
| Hebe | Python >=3.10, package 0.1.0, API v1 | Native backend/platform qualification |
| Core foundation | Release commit `e4b9ce67597fd406916d511461cc19659455d855` (0.1.5) | Exact compatible identity/storage/generation semantics |
| Core CLI | The same Core commit, `alphacore/interfaces/cli` (0.2.3); loader targets `alphahebe.api` | Loader/API compatibility and exact wheel identity |
| Diana | Development commit `13f1f5c09617a0ea6fc8892f40995fbe6b970fe9` and the [selected approval](../../alphahebe/integrations/diana/approval-20261204-13f1f5c0.json) | A matching 0.2.x version or same filename is insufficient |
| Apollo | Optional release commit `d5e4bb99817afab1b0de147576865818925734c6`; native-runtime API v1 | Producer/service presence does not validate tokens, policy, authorization or native sandbox execution |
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
`integrations.diana.runtime.provenance`. It binds the selected Diana development
content (`approval-20261204-13f1f5c0.json`, published AlphaDiana commit
`13f1f5c09617a0ea6fc8892f40995fbe6b970fe9`) to independently checked source and
wheel file maps. A missing, malformed or mismatched approval fails closed.
Development history preserves the original `pin.json`, provenance anchor and
earlier approvals. Public cuts replace private repository locations in those
records and update their bound digests; they are a new publication identity,
not a claim that historical environments used the public location. Earlier
records never provide an automatic runtime fallback.
Changing the approval also changes Hebe's implementation identity. Historical
records remain readable, but continuation or replay requires the recorded
environment or an explicit new run, never relabeling old evidence.

## Platforms

Native processes/containers, networking, CUDA/verl, MPS, serving and distributed
training each require their own environment checks. Source tests do not qualify
these routes or another platform. See [validation scope](validation.md).

The full Pi harness-bundle route requires the new Diana runtime resources in its
container image. An older image is not upgraded by installing the Python wheel.
Existing campaign attempts retain their frozen packages and images. Adoption
requires an explicit prompt-settings phase with the qualified image, preserving
old evidence and consumed budgets; a provider pin alone is not deployment. The development source is published at
[AlphaDiana](https://example.invalid/private-reference), not a public
AlphaDiana release. The dependency and approval select that exact same origin.
