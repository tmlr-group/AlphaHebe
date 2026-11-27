# Compatibility and public distribution readiness

**Status: public dependency qualification pending.** The current source manual is
not proof of an installable public release. A complete, hash-verified public
combination has not been published for these current interfaces. In particular,
the public AlphaCore/AlphaHebe destinations do not yet supply the required
artifacts. Do not resolve private Alpha package names from an arbitrary index.

| Component | Required contract | What version numbers do not prove |
| --- | --- | --- |
| Hebe | Python >=3.10, package 0.2.0, API v1 | Native backend/platform qualification |
| Core foundation | Declared `>=0.1.2,<0.2` range and actual required APIs | Exact compatible identity/storage/generation semantics |
| Core CLI | Declared `>=0.2.0,<0.3`; loader must target `alphahebe.api` | Some older builds use the removed `alphahebe.improvement_service.api`; equal CLI versions can differ |
| Diana | Exact `integrations/diana/pin.json` and trusted anchor | A matching 0.2.x version or same filename is insufficient |
| Apollo | Native-runtime API version 1 for trajectory projection; separate measured MCP environment for selected fixed-solver tools | Producer/service presence does not validate tokens, policy, authorization or native sandbox execution |
| verl | External clean Git checkout at `1876b06d0a3e4e71e06230be10af14492ca8a75b` | A copied directory or wheel does not satisfy the selected provenance check |
| Pi/OpenCode | Selected provider's pinned executable/SDK/image contract | Packaged API documentation does not install or qualify a harness |

## Release acceptance

A release owner must supply public source revisions that actually resolve,
wheel/source manifests with cryptographic hashes, complete ordinary dependency
locks and tested platform/interpreter profiles. Qualify the CLI/GUI against the
new Hebe API entrypoint and the exact Diana runtime against its anchor. Verify
installed resources and child-process provider identity outside source trees.

Preserve historical development combinations privately. Do not relabel their
hashes, swap only their repository URLs or claim old experiment receipts apply
to newly built wheels. Dependency qualification, registry publication and full
history/privacy export are separate from this documentation change.

## Platform boundaries

Source/interface tests can run without a GPU. Native process/container ownership,
networking, CUDA/verl, MPS, model serving and distributed training require their
own selected environments. A Mac result does not qualify Linux/NVIDIA; a Windows
documentation check does not qualify either native path. See
[validation scope](validation.md).
