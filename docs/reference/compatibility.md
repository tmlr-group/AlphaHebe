# Compatibility

**Public source publication is pending.** This candidate pins the source commits
listed below. Candidate installation and runtime qualification apply only to the
tested artifacts and profiles; they do not make an unpublished source publicly
obtainable. See [installation](../guides/installation.md).

| Component | Required contract | What version numbers do not prove |
| --- | --- | --- |
| Hebe | Python >=3.10, package 0.1.0, API v1 | Native backend/platform qualification |
| Core foundation | Release commit `e2a8c692c03439e61313badb3f27dc8aa4b8fcad` (0.1.5) | Exact compatible identity/storage/generation semantics |
| Core CLI | The same Core commit, `alphacore/interfaces/cli` (0.2.3); loader targets `alphahebe.api` | Loader/API compatibility and exact wheel identity |
| Diana | Release commit `9ff99826ad9c9c8b304d4df6582007a1e9e0e54d` and the [selected approval](../../alphahebe/integrations/diana/approval-20261129-9ff99826.json) | A matching 0.2.x version or same filename is insufficient |
| Apollo | Optional release commit `41b8373fd5eae49ba62e56242941a2939fca0549`; native-runtime API v1 | Producer/service presence does not validate tokens, policy, authorization or native sandbox execution |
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
`integrations.diana.runtime.provenance`. It binds Diana release source
`9ff99826ad9c9c8b304d4df6582007a1e9e0e54d` to independently checked source and
wheel file maps. This commit must become available at the public source URL
before public installation. A missing, malformed or mismatched approval fails closed.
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
