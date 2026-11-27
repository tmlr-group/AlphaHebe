# Install a compatible package set

## Current availability

A verified public AlphaHebe/Core/CLI/Diana/Apollo distribution combination is not
yet available. The public AlphaHebe and AlphaCore repository destinations do not
currently provide the source/artifacts needed for this installation. This guide
does not claim that `pip install alphahebe` from a public index produces a usable
current environment. Public repository names alone are not dependency identities.

The steps below are for a **supplied, independently verified wheelhouse and lock
file**. Obtain the release artifacts before running them. A maintainer must first
qualify their publicly retrievable sources, wheel hashes, ordinary dependencies
and selected platform. Do not substitute private source URLs with public URLs
while retaining commits that do not exist there.

## Select only the required components

| Route | First-party packages | Additional prerequisites |
| --- | --- | --- |
| Artifact/history API | Core, Hebe | PyYAML and the release's ordinary dependency lock |
| CLI improvement operations | Above plus Core CLI | CLI must resolve `alphahebe.api`, API version 1 |
| Native evaluation / harness optimization | Above plus Diana | Hebe's exact Diana pin and trusted file anchor; harness, task assets and an authorized model endpoint |
| Apollo trajectory projection | Core, Hebe, Apollo | Native-runtime API version 1, completed token-native results and caller-authorized scores |
| Fixed Pi + Apollo tools | Hebe `apollo-tools` extra; separate measured Apollo wheel environment with its `mcp` extra | Explicit interpreter/package digest and an admitted tool sandbox; never an automatic fallback |
| Model training | Selected packages above | Backend-specific engine, checkpoint/data, device and native dependency profile |

Version ranges in `pyproject.toml` express dependency bounds, not approval of every
combination. Two builds with the same version may expose different interfaces.
See [compatibility requirements](../reference/compatibility.md).

## Install from verified local artifacts

Use a fresh environment. Set `ALPHA_WHEELHOUSE` to the verified wheel directory and
`ALPHA_REQUIREMENTS` to a hash-locked requirements file for the chosen profile.
The file must include all transitive dependencies, not just Alpha packages.

```bash
python3 -m venv .venv
. .venv/bin/activate
: "${ALPHA_WHEELHOUSE:?Set the verified wheelhouse}"
: "${ALPHA_REQUIREMENTS:?Set the complete hash-locked requirements file}"
python -m pip install --no-index --find-links "$ALPHA_WHEELHOUSE"   --require-hashes -r "$ALPHA_REQUIREMENTS"
python -m pip check
python -I -c 'import alphahebe; from alphahebe import api; assert api.IMPROVEMENT_SERVICE_API_VERSION == 1; print(alphahebe.__file__)'
```

Run the final checks from outside the source checkout as well. For the CLI route,
verify an actual improvement command resolves the same installed Hebe, rather
than relying only on `--help`. For Diana, additionally run:

```bash
python -I -c 'from alphahebe.integrations.diana.runtime.provenance import verify_runtime; print(verify_runtime())'
```

Hebe's packaged `pin.json` and `provenance-anchor.json` must admit the selected
Diana build. Do not edit those files to make an unrelated wheel pass. Artifact
digest verification and installed provider verification are separate checks.

## Source assets and optional backends

The wheel contains the Python package, runtime skills, Pi/OpenCode proposal API
resources, backend configuration and licenses. It does not contain the shell
launchers or development test fixtures. Use the matching source distribution or
source tree for `scripts/run_baseline.py` and `examples/`.

Choose the [model learning](model_learning.md) and [verl](verl-installation.md)
profiles before installing native engines. Installation does not allocate a GPU,
start a model service or authorize an experiment. Keep the exact installed
environment and source assets used by a run for its recovery.
