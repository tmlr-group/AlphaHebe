# Installation

A verified public package combination is not yet published. These instructions
require a supplied **verified wheelhouse and complete hash-locked requirements
file**. See [compatibility](../reference/compatibility.md) for release requirements.
Hebe requires Python 3.10 or newer; use the version qualified for your package
set. The shell examples use Bash.

## Select components

| Route | First-party packages | Additional prerequisites |
| --- | --- | --- |
| Artifact/history API | Core, Hebe | PyYAML and the release's ordinary dependency lock |
| CLI improvement operations | Above plus Core CLI | CLI must resolve `alphahebe.api`, API version 1 |
| Native evaluation / harness optimization | Above plus Diana | Hebe's selected Diana approval and exact file anchor; harness, task assets and an authorized model endpoint |
| Apollo trajectory projection | Core, Hebe, Apollo | Native-runtime API version 1, completed token-native results and caller-authorized scores |
| Fixed Pi + Apollo tools | Hebe `apollo-tools` extra; separate measured Apollo wheel environment with its `mcp` extra | Explicit interpreter/package digest and an admitted tool sandbox; never an automatic fallback |
| Model training | Selected packages above | Backend-specific engine, checkpoint/data, device and native dependency profile |

## Install verified artifacts

`ALPHA_WHEELHOUSE` identifies the wheel directory and `ALPHA_REQUIREMENTS` the
complete lock file, including transitive dependencies. Installation uses a fresh
Conda environment. Python 3.12 is shown below; its version must match the selected
platform/profile lock (Hebe requires Python 3.10 or newer).

```bash
conda create -n alphahebe python=3.12 pip -y
conda activate alphahebe
: "${ALPHA_WHEELHOUSE:?Set the verified wheelhouse}"
: "${ALPHA_REQUIREMENTS:?Set the complete hash-locked requirements file}"
python -m pip install --no-index --find-links "$ALPHA_WHEELHOUSE" \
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
[selected approval](../../alphahebe/integrations/diana/approval-20261128.json).
Version ranges, a provider's own claimed commit, or a consistent RECORD alone do
not establish trust. Missing or invalid approval data never falls back to an
older record. Preserve the original environment for historical replay.

## Source assets and backends

The wheel includes Python code, runtime skills, proposal API resources, backend
configuration and licenses. Shell launchers require the matching sdist or source
tree; development tests require the full source checkout.

Prepare the selected [training](model_learning.md) or [verl](verl-installation.md)
profile separately. Retain the installed environment and source assets for recovery.
