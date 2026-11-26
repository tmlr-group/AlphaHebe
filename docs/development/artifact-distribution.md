# Verified provider artifacts in Hebe CI

Hebe CI consumes approved provider wheels rather than checking out private Core
or Diana source. `artifacts/combination.json` binds package versions, exact source
revisions and wheel SHA-256 values. `artifacts/registry.json` binds the reviewed
common validation tool and reserves provider-owned GHCR image references. Those
references are unpublished transport placeholders for this offline delivery;
they are not evidence of available registry artifacts. With the required
`--bundle` input, `scripts/fetch_artifacts.py` copies and validates the selected
local wheels before exposing installation constraints. It does not install packages.

The checked-in publication artifacts identify a historical release. The
current checkout uses `artifacts/ci-combination.json` and
`artifacts/ci-registry.json` for CI provider preparation. The core, Pi and
optional-method jobs select `alphacore,alphacore-cli`. The Diana integration job
adds the exact Diana wheel named by this manifest. Use the matching offline
bundle supplied by your operator. The packaged Diana pin and trusted file
anchor govern evaluator admission independently of transport.

The active `hebe-diana-admission-20261126` profile pairs Diana 0.2.4 at
`c6387b5d415d382927c2087c976d3bbcf776b7a0` with Core 0.1.4. The Mac operator
approved this combination for local offline use. Use the bundle manifest that
matches this profile. The registry tags reserve names for future publication.

For historical replay with the Diana 0.2.3 pin at `4387460b`, retain the
`apollo-pi-skydiscover-runtime-20261125` bundle and use the Hebe revision and
manifest recorded with that run.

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

Each provider owner produces its own approved offline artifacts. Hebe's workflow
does not publish or rebuild those providers. Source-build reproducibility evidence
belongs to the separately approved artifact production and combination records.
Ordinary Python and npm dependencies still use their existing installation paths;
artifact distribution does not make those dependencies fully offline.

Hebe's artifact verification workflow builds only its own manifest-selected
approved wheel when its configured main-branch paths change. Registry image creation,
authentication and push require an explicit manual `publish_registry=true` dispatch on main; the default
is false. These optional future publication steps are not invoked by current
offline delivery. A reviewed manifest promotion changes the approved artifact
combination; it does not publish a GHCR image or grant Linux runtime acceptance.

## Offline or pre-provisioned runner

Obtain the matching `hebe-diana-admission-20261126` offline bundle. Its
`manifest.json` must match `artifacts/ci-combination.json`, and
`package_combination.py` must match the validator hash in `artifacts/ci-registry.json`.
For the core profile, the `wheels/` directory only needs the Core and CLI wheels
selected by that manifest.

From the Hebe checkout, set `ALPHAHEBE_ARTIFACT_BUNDLE` to the absolute path
of that pre-provisioned bundle. With Python 3.10+ and uv available, run:

```sh
quick_root="$(mktemp -d)"
python3 -m venv "$quick_root/env"
. "$quick_root/env/bin/activate"

python scripts/fetch_artifacts.py \
  --manifest artifacts/ci-combination.json \
  --registry artifacts/ci-registry.json \
  --bundle "$ALPHAHEBE_ARTIFACT_BUNDLE" \
  --output "$quick_root/providers" \
  --packages alphacore,alphacore-cli --candidate alphahebe
uv pip install --python "$VIRTUAL_ENV/bin/python" \
  --constraint "$quick_root/providers/constraints.txt" -e '.[dev]'
python -m pip check
```

Check that `providers/receipt.json` says `status: prepared` and
`transport: offline` with `alphacore` and `alphacore-cli` selected. The
dependency check should report `No broken requirements found.` uv can resolve
the ordinary dependencies from a populated cache with `UV_OFFLINE=1`.

Add `alphadiana` to `--packages` and select the relevant Hebe extras for the Diana
profile. The bundle must contain every requested wheel and must match the
repository's approved manifest and validation-tool identity. An earlier fetch
output is also a valid bundle, but only for its available provider subset.
Use a new output directory for every fetch. Constraints contain absolute local
wheel URLs and must be regenerated after moving a bundle. The
[offline evaluator runbook](../guides/native-diana-evaluator.md) gives the exact
three-provider install, scoring and sampling commands.

The candidate exemption removes only Hebe's released-wheel constraint so CI can
test the current source. Every other Alpha package remains bound to an exact
local wheel or a deliberately unavailable path. Keep these constraints on all
subsequent pip commands; removing them would allow unintended first-party
resolution. Verify the fetch receipt before installation. Wheel download and
integrity checks do not establish GPU, native training, simulator or model
acceptance.

The checked-in workflow uses this explicit `--bundle` route. Its selected bundle
must match `artifacts/ci-combination.json` exactly. Keep the manifest, validator
and fetch receipt with the wheels.

## Local consumer validation

Set `ALPHAHEBE_TEST_ARTIFACT_BUNDLE` to an approved bundle to run the offline
consumer tests with actual selected wheels:

```sh
ALPHAHEBE_TEST_ARTIFACT_BUNDLE=/approved/hebe-diana-admission-20261126 \
  python -m pytest tests/contracts/test_ci_dependencies.py -q -rs
```

The tests exercise a second offline fetch, isolated pip installation under the
emitted constraints, refusal of unselected providers, and wheel tampering. Tests
that require real artifacts report an explicit skip when no bundle is supplied;
invalid-input and workflow-contract checks remain available without it. CI sets
the variable to its verified fetch output. A local offline pass does not claim
that hosted CI has a staged bundle or that private GHCR publication is configured.
