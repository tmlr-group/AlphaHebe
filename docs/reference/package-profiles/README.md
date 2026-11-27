# Current package profiles

The current profile is `mac-arm64-core-layout-20261127`.

These descriptors bind approved provider-wheel versions, source revisions and
hashes for the current offline development/evaluator profile. They are source
references for preparing a selected environment, rather than runtime package data.

| File | Purpose |
| --- | --- |
| [ci-combination.json](ci-combination.json) | Approved six-package combination; callers select the subset required by their profile. |
| [ci-registry.json](ci-registry.json) | Matching manifest/validator hashes and provider-owned transport references. |

Use the [offline evaluator runbook](../../guides/native-diana-evaluator.md) and
[artifact guide](../../development/artifact-distribution.md). The source candidate
can be supplied through the existing explicit candidate override; it does not
replace the approved manifest's identities.

The earlier canonical-only release lives in
[historical package profiles](../../validation/package-profiles/canonical-only-0.2/README.md).
The historical manifests and earlier runtime admission remain unchanged.
The current descriptors select the new offline artifacts and matching Diana pin. Registry names alone do not establish that
images have been published.
