# Verified provider artifacts for Hebe

The current offline profile is `mac-arm64-core-layout-20261127`, selected by
[`ci-combination.json`](../reference/package-profiles/ci-combination.json) and
[`ci-registry.json`](../reference/package-profiles/ci-registry.json). It pairs
reorganized Core with Diana's explicit workspace metadata and observation identity.
Hebe's packaged pin and independent file anchor admit the exact Diana artifact.
Version ranges and the descriptor alone do not establish runtime admission.

Obtain `alpha-core-layout-20261127.tar.gz` and its checksum from the matching
AlphaSystems-artifacts GitHub release. Repository access is required. This is an offline
maintainer bundle, not public-index or Linux/CUDA qualification. Verify its outer
checksum and extracted `SHA256SUMS` before running the bundled tools. It includes
`fetch_artifacts.py`, the canonical validator, original wheels and build receipts.
The retired repository utility paths are not required for this workflow.

Set `ALPHAHEBE_ARTIFACT_BUNDLE` to the extracted bundle directory. For Core/CLI
source development, prepare a new provider directory:

```sh
python "$ALPHAHEBE_ARTIFACT_BUNDLE/fetch_artifacts.py"   --manifest docs/reference/package-profiles/ci-combination.json   --registry docs/reference/package-profiles/ci-registry.json   --bundle "$ALPHAHEBE_ARTIFACT_BUNDLE" --output /new/path/providers   --packages alphacore,alphacore-cli --candidate alphahebe
```

For the Diana profile add `alphadiana` to `--packages`; retain the resulting
constraints on installation commands. Provision the selected ordinary dependency
profile separately. Source candidates use the explicit candidate exemption;
other first-party packages remain bound to exact local wheels or unavailable
sentinel paths. Fetch into a new directory after moving a bundle because the
emitted constraints contain absolute file URLs.

The combination passes offline retrieval, full six-package installation,
wheel/source/RECORD checks and the recorded installed-wheel `verified` workload.
Apollo solves with a local Qwen model on Metal, Diana scores and resumes the run,
and Hebe completes two recipe trials. This covers one macOS/Python profile, not
all benchmark, native training or GPU combinations.

Historical profiles remain under [validation records](../validation/package-profiles/).
Keep original manifests, artifacts and Hebe implementations for replay. Registry
names reserve transport references and do not claim published OCI availability.
