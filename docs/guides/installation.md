# Installation

This candidate fixes first-party dependencies to the release commits below.
The source installation becomes publicly usable when these exact commits are
published in the named public repositories. Until then, use the verified
candidate wheel route below; a private validation is not public availability.
Hebe requires Python 3.10 or newer. The shell examples use Bash.

| Dependency | Release commit | Installation |
| --- | --- | --- |
| Core 0.1.5 | `e2a8c692c03439e61313badb3f27dc8aa4b8fcad` | Required |
| Core CLI 0.2.3 | Same Core commit, `alphacore/interfaces/cli` | `cli` extra |
| Diana 0.2.4 | `9ff99826ad9c9c8b304d4df6582007a1e9e0e54d` | `diana` extra |
| Apollo 0.3.0 | `41b8373fd5eae49ba62e56242941a2939fca0549` | `apollo` extra |

These are immutable selections in [package metadata](../../pyproject.toml),
not moving branch names. From the matching Hebe checkout or unpacked sdist:

```bash
conda create -n alphahebe python=3.12 pip -y
conda activate alphahebe
python -m pip install ".[cli,diana,gepa]"
python -m pip check
```

Add `apollo` only for trajectory projection. Fixed Pi + Apollo tools continues
to require a separately measured Apollo environment and its explicit sandbox.

## Select components

| Route | First-party packages | Additional prerequisites |
| --- | --- | --- |
| Artifact/history API | Core, Hebe | PyYAML and the release's ordinary dependency lock |
| CLI improvement operations | Above plus Core CLI | CLI must resolve `alphahebe.api`, API version 1 |
| Native evaluation / harness optimization | Above plus Diana | Hebe's selected Diana approval and exact file anchor; harness, task assets and an authorized model endpoint |
| Apollo trajectory projection | Core, Hebe, Apollo | Native-runtime API version 1, completed token-native results and caller-authorized scores |
| Fixed Pi + Apollo tools | Hebe `apollo-tools` extra; separate measured Apollo wheel environment with its `mcp` extra | Explicit interpreter/package digest and an admitted tool sandbox; never an automatic fallback |
| Model training | Selected packages above | Backend-specific engine, checkpoint/data, device and native dependency profile |

## Install verified candidate artifacts

`ALPHA_WHEELHOUSE` identifies the wheel directory and `ALPHA_REQUIREMENTS` the
complete lock file, including transitive dependencies. Installation uses a fresh
Conda environment. Python 3.12 is shown below; its version must match the selected
platform/profile lock (Hebe requires Python 3.10 or newer).
The wheelhouse must contain the exact providers built from the commits above.
Resolve this lock from the verified wheel artifacts themselves: Hebe's source
dependency URLs are not substituted with unrelated same-version index packages.

```bash
conda create -n alphahebe python=3.12 pip -y
conda activate alphahebe
: "${ALPHA_WHEELHOUSE:?Set the verified wheelhouse}"
: "${ALPHA_REQUIREMENTS:?Set the complete hash-locked requirements file}"
python -m pip install --no-index --no-deps --find-links "$ALPHA_WHEELHOUSE" \
  --require-hashes -r "$ALPHA_REQUIREMENTS"
python -m pip check
python -I -c 'import alphahebe; from alphahebe import api; assert api.IMPROVEMENT_SERVICE_API_VERSION == 1; print(alphahebe.__file__)'
```

Repeat the installed checks outside the source checkout. For the CLI route,
verify an actual improvement command resolves the same Hebe installation. For Diana:

```bash
python -I -c 'from alphahebe.integrations.diana.runtime.provenance import verify_runtime; print(verify_runtime())'
```

The Diana wheel must match the pin and trusted file maps in the packaged
[selected approval](../../alphahebe/integrations/diana/approval-20261129-9ff99826.json).
Version ranges, a provider's own claimed commit, or a consistent RECORD alone do
not establish trust. Missing or invalid approval data never falls back to an
older record. Preserve the original environment for historical replay.

`--no-deps` applies only to this complete, hash-locked wheel profile. Every
ordinary dependency must be listed in that lock, and the installed providers
must be checked against the selected source/wheel identities. It prevents pip
from fetching the public Git URLs while validating unpublished candidate wheels;
`pip check` remains required. It is not a way to admit a different provider build.

## Source assets and backends

The wheel includes Python code, runtime skills, proposal API resources, backend
configuration and licenses. Shell launchers require the matching sdist or source
tree; development tests require the full source checkout.

Prepare the selected [training](model_learning.md) or [verl](verl-installation.md)
profile separately. Retain the installed environment and source assets for recovery.
