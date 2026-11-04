# Verified provider artifacts in Hebe CI

Hebe CI consumes approved provider wheels rather than checking out private Core
or Diana source. `artifacts/combination.json` binds package versions, exact source
revisions and wheel SHA-256 values. `artifacts/registry.json` identifies the
provider-owned GHCR images and the reviewed common validation tool.
`scripts/fetch_artifacts.py` retrieves the selected wheels and validates them
before exposing installation constraints. It does not install packages.

The core, Pi and optional-method jobs select `alphacore,alphacore-cli`. The Diana
integration job additionally selects `alphadiana`. Each job installs and tests
its own Hebe checkout or newly built Hebe wheel. Apollo and GUI remain blocked in
these profiles; the Diana integration retains its installed-provider provenance
check outside the source checkout. Diana's packaged pin and trusted file anchor
are unchanged.

## GitHub Actions access

The workflow uses the job's built-in `github.token` with `packages: read` to log
in to GHCR. Docker credentials live in a new temporary `DOCKER_CONFIG` directory
that is removed when the fetch step exits. No `ALPHACORE_READ_TOKEN`,
`ALPHADIANA_READ_TOKEN`, private source checkout or first-party submodule is
needed by this workflow.

Before online CI can pass, each selected private GHCR package must be published
and configured to permit this repository's Actions workflow to read it. Grant
package read access to the Hebe repository through the package's Actions access
settings. A workflow permission declaration does not grant access to an unrelated
private package by itself. Missing publication or access is an external setup
failure, not a successful dependency or test check. Fork workflows can have
additional token restrictions; do not expose credentials to untrusted code to
work around them.

The provider owners publish their own approved artifacts. Hebe's workflow does
not publish or rebuild those providers. Source-build reproducibility evidence
belongs to the separately approved artifact production and combination records.
Ordinary Python and npm dependencies still use their existing installation paths;
artifact distribution does not make those dependencies fully offline.

## Offline or pre-provisioned runner

A trusted operator can provide a previously verified bundle with
`manifest.json`, `package_combination.py` and a `wheels/` directory. This removes
registry access from the fetch operation without adding provider source or wheels
to the Hebe repository:

```sh
python scripts/fetch_artifacts.py \
  --manifest artifacts/combination.json \
  --registry artifacts/registry.json \
  --bundle /approved/training-cleanup-handoff \
  --output /new/alpha-providers \
  --packages alphacore,alphacore-cli --candidate alphahebe
python -m pip install -c /new/alpha-providers/constraints.txt -e '.[dev]'
```

Add `alphadiana` to `--packages` and select the relevant Hebe extras for the Diana
profile. The bundle must contain every requested wheel and must match the
repository's approved manifest and validation-tool identity. An earlier fetch
output is also a valid bundle, but only for its available provider subset.
Use a new output directory for every fetch. Constraints contain absolute local
wheel URLs and must be regenerated after moving a bundle.

The candidate exemption removes only Hebe's released-wheel constraint so CI can
test the current source. Every other Alpha package remains bound to an exact
local wheel or a deliberately unavailable path. Keep these constraints on all
subsequent pip commands; removing them would allow unintended first-party
resolution. Verify the fetch receipt before installation. Wheel download and
integrity checks do not establish GPU, native training, simulator or model
acceptance.

The checked-in workflow currently uses GHCR. A self-hosted runner that has an
approved bundle can use the explicit `--bundle` command instead of its registry
login/fetch step; merely copying wheels onto that runner does not automatically
change workflow behavior.

## Local consumer validation

Set `ALPHAHEBE_TEST_ARTIFACT_BUNDLE` to an approved bundle to run the offline
consumer tests with actual selected wheels:

```sh
ALPHAHEBE_TEST_ARTIFACT_BUNDLE=/approved/training-cleanup-handoff \
  python -m pytest tests/alphahebe/test_ci_dependencies.py -q -rs
```

The tests exercise a second offline fetch, isolated pip installation under the
emitted constraints, refusal of unselected providers, and wheel tampering. Tests
that require real artifacts report an explicit skip when no bundle is supplied;
invalid-input and workflow-contract checks remain available without it. CI sets
the variable to its verified fetch output. A local offline pass does not claim
that private GHCR publication or repository access has been configured.
