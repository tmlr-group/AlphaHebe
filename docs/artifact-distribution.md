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
are governed independently of the transport configuration.

## Offline GitHub Actions inputs

Consumer CI requires a preprovisioned approved offline bundle. Set the manual
`artifact_bundle` workflow input or the repository variable
`ALPHAHEBE_ARTIFACT_BUNDLE` to its absolute path **on the selected runner**.
The input is passed through an environment variable, and every provider step
requires the directory before invoking the shared fetcher with `--bundle`.
Missing inputs fail preparation; there is no registry fallback or successful skip.
Consumer jobs use only `contents: read`; no package token, registry login,
private provider source checkout or first-party submodule is involved.

The workflow still selects GitHub-hosted `ubuntu-latest`. Those fresh runners do
not preserve a path on the operator's Mac or Linux server. Merely setting the
input or variable does not stage a bundle. Hosted CI remains blocked until an
approved staging mechanism supplies that exact bundle to each job. This change
does not add a downloader, token or self-hosted runner. Keep local acceptance
and CI status separate, and do not claim these jobs passed without their runs.

The provider owners publish their own approved artifacts. Hebe's workflow does
not publish or rebuild those providers. Source-build reproducibility evidence
belongs to the separately approved artifact production and combination records.
Ordinary Python and npm dependencies still use their existing installation paths;
artifact distribution does not make those dependencies fully offline.

Hebe's artifact verification workflow builds only its own historical approved
wheel on automatic main pushes. Registry image creation, authentication and push
require an explicit manual `publish_registry=true` dispatch on main; the default
is false. These optional future publication steps are not invoked by current
offline delivery. This transport correction does not promote the checked-in
historical combination or qualify the current Linux candidate.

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

The checked-in workflow uses this explicit `--bundle` route. Its selected bundle
must match the checked-in historical manifest until a separate reviewed
combination is promoted; the current Linux candidate is not interchangeable with
that historical bundle. Staging only loose wheels is insufficient.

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
that hosted CI has a staged bundle or that private GHCR publication is configured.
