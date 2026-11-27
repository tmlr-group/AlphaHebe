# Verified provider artifacts for Hebe

Hebe validation consumes approved provider wheels. The current checkout uses
[`ci-combination.json`](../reference/package-profiles/ci-combination.json) and
[`ci-registry.json`](../reference/package-profiles/ci-registry.json) for offline
provider preparation. They bind package versions, exact source revisions,
wheel hashes, the reviewed validator and provider-owned transport references.
The core, Pi and optional-method profiles select `alphacore,alphacore-cli`;
the Diana integration profile adds the exact Diana wheel named by the manifest.
The packaged Diana pin and trusted anchor govern evaluator admission separately.

The earlier approved publication combination is preserved under
[canonical-only 0.2](../validation/package-profiles/canonical-only-0.2/README.md).
The publication workflow continues to select that historical combination;
relocation does not upgrade its pins or make it the current evaluator profile.
Registry references reserve transport names and do not prove published images
are available. With the required `--bundle` input, `scripts/fetch_artifacts.py`
copies and validates selected local wheels before exposing installation
constraints. It does not install packages.

The active `mac-arm64-coverage-closeout-20261126-c64c15f` profile pairs Diana 0.2.4 at
`2133a5cc84ee6aa19bbce31b7d1b3be6ca1a61d9` with Core 0.1.4. The Mac operator
approved this combination for local offline use. Use the bundle manifest that
matches this profile. The registry tags reserve names for future publication.

For historical replay with Diana 0.2.4 at `c6387b5d415d382927c2087c976d3bbcf776b7a0`, retain the
`hebe-diana-admission-20261126` offline bundle and its recorded Hebe revision.

For historical replay with the Diana 0.2.3 pin at `4387460b`, retain the
`apollo-pi-skydiscover-runtime-20261125` bundle and use the Hebe revision and
manifest recorded with that run.

## Artifact verification and publication

Each provider owner produces its own approved offline artifacts. Source-build
reproducibility evidence belongs to the approved artifact production and
combination records. Install ordinary Python and npm dependencies separately
using the selected profile.

When enabled, Hebe's artifact verification workflow builds its own
manifest-selected wheel when its configured main-branch paths change. Registry
image creation, authentication and push require a manual dispatch on main
with `publish_registry=true`. The default is false. Use the separate platform
validation profile to establish Linux runtime acceptance.

## Offline or pre-provisioned runner

Obtain the matching `mac-arm64-coverage-closeout-20261126-c64c15f` offline bundle. Its
`manifest.json` must match `docs/reference/package-profiles/ci-combination.json`, and
`package_combination.py` must match the validator hash in `docs/reference/package-profiles/ci-registry.json`.
For the core profile, the `wheels/` directory only needs the Core and CLI wheels
selected by that manifest.

From the Hebe checkout, set `ALPHAHEBE_ARTIFACT_BUNDLE` to the absolute path
of that pre-provisioned bundle. With Python 3.10+ and uv available, run:

```sh
quick_root="$(mktemp -d)"
python3 -m venv "$quick_root/env"
. "$quick_root/env/bin/activate"

python scripts/fetch_artifacts.py \
  --manifest docs/reference/package-profiles/ci-combination.json \
  --registry docs/reference/package-profiles/ci-registry.json \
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

The candidate exemption removes Hebe's released-wheel constraint so these checks
exercise the current source. Every other Alpha package remains bound to an exact
local wheel or a deliberately unavailable path. Keep these constraints on all
subsequent pip commands; removing them would allow unintended first-party
resolution. Verify the fetch receipt before installation. Wheel download and
integrity checks do not establish GPU, native training, simulator or model
acceptance.

Keep the manifest, validator and fetch receipt with the wheels.

## Local consumer validation

Set `ALPHAHEBE_TEST_ARTIFACT_BUNDLE` to an approved bundle to run the offline
consumer tests with actual selected wheels:

```sh
ALPHAHEBE_TEST_ARTIFACT_BUNDLE=/approved/mac-arm64-coverage-closeout-20261126-c64c15f \
  python -m pytest tests/contracts/test_ci_dependencies.py -q -rs
```

The tests exercise a second offline fetch, isolated pip installation under the
emitted constraints, refusal of unselected providers, and wheel tampering. Tests
that require real artifacts report an explicit skip when no bundle is supplied.
Invalid-input and publication workflow checks run in either case.
