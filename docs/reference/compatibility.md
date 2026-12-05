# Compatibility

AlphaHebe pins its first-party dependencies to the selected source commits
listed below. Installation and runtime qualification apply only to the tested
artifacts and profiles. See [installation](../guides/installation.md).

| Component | Required contract | What version numbers do not prove |
| --- | --- | --- |
| Hebe | Python >=3.10, package 0.1.0, API v1 | Native backend/platform qualification |
| Core foundation | Release commit `e4b9ce67597fd406916d511461cc19659455d855` (0.1.5) | Exact compatible identity/storage/generation semantics |
| Core CLI | The same Core commit, `alphacore/interfaces/cli` (0.2.3); loader targets `alphahebe.api` | Loader/API compatibility and exact wheel identity |
| Diana | Public commit `fd8d9c965aece5b9b465c31299bc78737e9e9557` and the [selected approval](../../alphahebe/integrations/diana/approval-20261205-public-fd8d9c96.json) | A matching 0.2.x version or same filename is insufficient |
| Apollo | Optional release commit `d5e4bb99817afab1b0de147576865818925734c6`; native-runtime API v1 | Producer/service presence does not validate tokens, policy, authorization or native sandbox execution |
| verl | External clean Git checkout at `1876b06d0a3e4e71e06230be10af14492ca8a75b` | A copied directory or wheel does not satisfy the selected provenance check |
| Pi/OpenCode | Selected provider's pinned executable/SDK/image contract | Packaged API documentation does not install or qualify a harness |

## Release requirements

The owner-approved [2026-12-05 r2 public macOS arm64 combination](https://github.com/tmlr-group/AlphaHebe/releases/tag/coordinated-macos-arm64-20261205-r2)
has a [downloadable installation profile](../guides/installation.md#published-macos-arm64-combination).
Its frozen public sources are Core `e4b9ce67597fd406916d511461cc19659455d855`,
Diana `48541ff810467ee356e3c370de295d42e9ec7bc5`, Apollo
`d5e4bb99817afab1b0de147576865818925734c6`, and Hebe
`141d8505b46a383f7a727a54a5ea1b865aceb682`. The new public Diana source and
wheel maps contain 1,010 files and equal the then-selected internal 13f1f5c0 content;
the public wheel ships its independently mapped approval. All 15 internal
trust resources remain unchanged in their original environment.

The release manifest SHA256 is
`5884aa24a2e0fdbfc8fac5b4a9f3c84939c8b6a8880a6f8e41a616d6e9e9cf01`.
Its [source/wheel mapping](https://github.com/tmlr-group/AlphaHebe/releases/download/coordinated-macos-arm64-20261205-r2/source-wheel-mapping.json)
and [final acceptance](https://github.com/tmlr-group/AlphaHebe/releases/download/coordinated-macos-arm64-20261205-r2/final-acceptance.json)
bind the actual downloaded artifacts to this profile. Final-URL verification
covers normal and hash-locked installation, real local Qwen scoring and
consistent-RECORD tamper refusal in the parent and isolated worker. Podman
launcher controls use an info-only substitute; real containers and other
platforms remain outside the profile. No release-20261129 backport was made.

Publish resolvable source revisions, hashed wheels/source manifests, complete
dependency locks and tested platform profiles. Verify CLI/GUI loading through
`alphahebe.api`, Diana's pin/anchor and installed worker/resource identities
outside source trees.

Keep historical combinations and raw evidence privately. Changing repository URLs
does not make old commits publicly available; new builds require their own
validation. Registry publication and full history/privacy review are separate gates.

The current Diana approval is selected explicitly by `ACTIVE_APPROVAL` in
`integrations.diana.runtime.provenance`. It binds the selected Diana development
content (`approval-20261205-public-fd8d9c96.json`, selected commit
`fd8d9c965aece5b9b465c31299bc78737e9e9557`) to independently checked source and
wheel file maps. A missing, malformed or mismatched approval fails closed.
The private development repository preserves the original `pin.json`, provenance anchor and
earlier approvals. This candidate contains only its selected active approval. A public cut requires independently checked source and wheel maps for the new
public commit and a separately reviewed approval. Repository URL substitution
alone does not publish or approve a source identity. Earlier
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
old evidence and consumed budgets; a provider pin alone is not deployment. The dependency and selected approval bind the exact same origin. Credentials
are required for the selected internal development source. The separately
published r2 wheel combination has its own public source identity and approval.


## Public release candidate

The selected AlphaDiana 0.2.4 provider is pinned to public commit fd8d9c965aece5b9b465c31299bc78737e9e9557. Its 1,017 source and wheel package files match the previously validated provider byte for byte. The current release acceptance covers GEPA, ComBEE, TextGrad, SkillOpt, Meta-Harness, AFlow, SFT and GRPO minimum execution paths; it does not claim full benchmark coverage. Historical runs retain their original environments and approvals.
