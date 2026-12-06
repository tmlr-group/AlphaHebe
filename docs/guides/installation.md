# Installation

The source checkout pins first-party dependencies to the selected commits below.
Hebe requires Python 3.10 or newer. The shell examples use Bash.

| Dependency | Selected source commit | Installation |
| --- | --- | --- |
| Core 0.1.5 | `e4b9ce67597fd406916d511461cc19659455d855` | Required |
| Core CLI 0.2.3 | Same Core commit, `alphacore/interfaces/cli` | `cli` extra |
| Diana v0.2.1 source (distribution 0.2.4) | Public release pin `1ae085fc2bbf0303608b7130ca55af0d48493d34` | `diana` extra; source access required |
| Apollo 0.3.0 | `d5e4bb99817afab1b0de147576865818925734c6` | `apollo` extra |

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

## Compatible source set and cold installation

Use the four commits selected above with this Hebe checkout. Previously frozen
release branches are not interchangeable with this set: equal distribution
versions do not imply equal dependency origins or runtime approvals. The
published wheel combination below has its own independent identities.

For all six distributions, start a fresh Python 3.12 environment and record the
Hebe checkout commit alongside pip's source report:

```bash
git rev-parse HEAD
python3.12 -m venv /absolute/new/source-env
/absolute/new/source-env/bin/python -m pip install --no-cache-dir \
  --report /absolute/new/source-install.json ".[cli,diana,gepa,apollo]" \
  'alphacore-serving @ git+https://github.com/tmlr-group/AlphaCore.git@e4b9ce67597fd406916d511461cc19659455d855#subdirectory=alphacore/serving'
/absolute/new/source-env/bin/python -m pip check
/absolute/new/source-env/bin/python -I -c 'from alphahebe.integrations.diana.runtime.provenance import verify_runtime; assert verify_runtime()["commit"] == "1ae085fc2bbf0303608b7130ca55af0d48493d34"'
```

To check genuinely cold public access, prefix the install command with
`GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0=
GIT_CONFIG_KEY_1=credential.interactive GIT_CONFIG_VALUE_1=false
GIT_TERMINAL_PROMPT=0`. Run the variables and command on the same shell line.
The current pins need no private credentials. A cache hit alone does not test
cold access. A source report records VCS origins; it is not an archive hash lock.

The public-pin set is the supported successor for new source installations.
Historical environments may still select private HTTPS pins; retain them for
replay, rather than treating their transport recipe as a newly qualified release. Retain their
approved revisions and use credentials authorized for those repositories. If
SSH access is already configured, a command-local Git transport rewrite is an
alternative (set `PRIVATE_GITHUB_OWNER` to the authorized owner):

```bash
GIT_CONFIG_COUNT=1 \
GIT_CONFIG_KEY_0="url.git@github.com:${PRIVATE_GITHUB_OWNER}/.insteadOf" \
GIT_CONFIG_VALUE_0="https://github.com/${PRIVATE_GITHUB_OWNER}/" \
GIT_TERMINAL_PROMPT=0 python -m pip install --no-cache-dir ".[cli,diana,gepa]"
```

This changes transport for that invocation only. It does not upgrade a pin,
change an approval, or make a private repository public.

## Published macOS arm64 combination

[Coordinated release 2026-12-05 r2](https://github.com/tmlr-group/AlphaHebe/releases/tag/coordinated-macos-arm64-20261205-r2)
provides six exact wheels and a 50-input runtime lock for CPython 3.12 on macOS
arm64. Its [manifest](https://github.com/tmlr-group/AlphaHebe/releases/download/coordinated-macos-arm64-20261205-r2/manifest.json),
[registry descriptor](https://github.com/tmlr-group/AlphaHebe/releases/download/coordinated-macos-arm64-20261205-r2/registry.json),
and [owner publication approval](https://github.com/tmlr-group/AlphaHebe/releases/download/coordinated-macos-arm64-20261205-r2/publication-approval.json)
identify the approved sources and archive hashes. The published Hebe wheel
selects `approval-public-48541ff81046.json`, admitting public Diana revision
`48541ff810467ee356e3c370de295d42e9ec7bc5`. The source checkout's selected Diana v2 provider above remains explicit in its own metadata and approval.

From a new directory outside the checkout:

```bash
curl --fail --location --output runtime.lock \
  https://github.com/tmlr-group/AlphaHebe/releases/download/coordinated-macos-arm64-20261205-r2/runtime.lock
printf '%s  runtime.lock\n' \
  0074144cf99cb26c3703bdf08bb75847b463b8f3024db015ebbfcaa155c10ed3 \
  | shasum -a 256 -c -
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r runtime.lock
.venv/bin/python -m pip check
.venv/bin/python -I -c 'from alphahebe.integrations.diana.runtime.provenance import verify_runtime; assert verify_runtime()["commit"] == "48541ff810467ee356e3c370de295d42e9ec7bc5"'
```

This lock fetches all six first-party artifacts from their final public release
URLs with exact hashes. Final-URL normal resolution and moved-bundle hash-locked
installation passed, followed by real local Qwen text scoring and zero-request
parent/worker tamper rejection. See the [final acceptance record](https://github.com/tmlr-group/AlphaHebe/releases/download/coordinated-macos-arm64-20261205-r2/final-acceptance.json).
One third-party input is an sdist; its isolated build requirements are not all
frozen. This profile covers basic CLI/serving imports and Hebe/Diana text
evaluation. Optional scientific domains, full Apollo agents, training,
Linux/CUDA and real Podman containers require separate qualification.

## Consumer verification and bundle relocation

Use the versioned [consumer verifier](../../scripts/distribution/verify_release.py) from a
pinned current source checkout or matching sdist. The historical r2 sdist
predates this tool. Record that checkout's commit and the script's SHA-256;
keep this verifier separate from the target installation. Obtain the authorized
source URL and immutable revision from the matching delivery record:

```bash
git clone "$HEBE_SOURCE_URL" "$HEBE_SOURCE"
git -C "$HEBE_SOURCE" checkout --detach "$HEBE_REVISION"
git -C "$HEBE_SOURCE" rev-parse HEAD
shasum -a 256 "$HEBE_SOURCE/scripts/distribution/verify_release.py"
```

Compare both identities with that record before execution. Its environment
needs Python 3.12 and `packaging==26.4`. It accepts approved-release manifests
without changing them into pending candidates.

Set `HEBE_SOURCE`, `BUNDLE` and `FINAL_ENV` to absolute paths. Download r2's
`manifest.json`, `publication-approval.json` and `runtime.lock` from the release
linked above. Obtain the manifest digest independently from the trusted
publication record; the selected r2 digest is
`5884aa24a2e0fdbfc8fac5b4a9f3c84939c8b6a8880a6f8e41a616d6e9e9cf01`.
Verify the lock digest shown above before downloading its archives:

```bash
python3.12 -m venv /absolute/new/verifier-env
/absolute/new/verifier-env/bin/python -m pip install packaging==26.4
export VERIFY_PYTHON=/absolute/new/verifier-env/bin/python
export MANIFEST_SHA256=5884aa24a2e0fdbfc8fac5b4a9f3c84939c8b6a8880a6f8e41a616d6e9e9cf01
"$VERIFY_PYTHON" -m pip download --no-deps --require-hashes \
  -r "$BUNDLE/runtime.lock" -d "$BUNDLE/wheels"
"$VERIFY_PYTHON" -I "$HEBE_SOURCE/scripts/distribution/verify_release.py" verify \
  --manifest "$BUNDLE/manifest.json" --manifest-sha256 "$MANIFEST_SHA256" \
  --requirements "$BUNDLE/runtime.lock" --wheelhouse "$BUNDLE/wheels" \
  --approval "$BUNDLE/publication-approval.json"
python3.12 -m venv "$FINAL_ENV"
"$VERIFY_PYTHON" -I "$HEBE_SOURCE/scripts/distribution/verify_release.py" install \
  --manifest "$BUNDLE/manifest.json" --manifest-sha256 "$MANIFEST_SHA256" \
  --requirements "$BUNDLE/runtime.lock" --wheelhouse "$BUNDLE/wheels" \
  --approval "$BUNDLE/publication-approval.json" --python "$FINAL_ENV/bin/python" \
  --pip-report "$BUNDLE/final-url-install.json"
```

`verify` checks the original manifest and publication decision, exact six-package
inventory, lock digest and rows, archive hashes, METADATA and complete RECORD.
`install` uses normal pip resolution with the original final URLs and hash lock,
then checks every locked distribution's origin/hash, first-party payload bytes,
selected extras' recursive dependency closure, Diana approval and `pip check`.
Use `installed` with the same arguments, excluding `--pip-report`, to repeat
the installed verification. An empty environment passing `pip check` is refused.

To relocate the downloaded bundle, move it, set `BUNDLE` to its new absolute
location and create a second empty environment. Keep the verified final-URL
environment available as an independent reference:

```bash
python3.12 -m venv /absolute/new/moved-env
"$VERIFY_PYTHON" -I "$HEBE_SOURCE/scripts/distribution/verify_release.py" install \
  --manifest "$BUNDLE/manifest.json" --manifest-sha256 "$MANIFEST_SHA256" \
  --requirements "$BUNDLE/runtime.lock" --wheelhouse "$BUNDLE/wheels" \
  --approval "$BUNDLE/publication-approval.json" \
  --python /absolute/new/moved-env/bin/python --relocated \
  --reference-python "$FINAL_ENV/bin/python" \
  --pip-report "$BUNDLE/moved-install.json"
```

Changing only six top-level URLs leaves the published wheels' final-URL
`Requires-Dist` entries intact. In a fresh disposable environment, this negative
example requests conflicting local and final-URL origins and must fail normal
resolution (network access is still needed to inspect the declared URLs):

```bash
python -m pip install --dry-run --ignore-installed "$BUNDLE"/wheels/alpha*.whl
```

Do not interpret that failure as permission to skip dependency verification.
The verifier first remeasures the complete reference installation. Only then
may it use a temporary lock with the six wheel URLs changed to local paths and
`--no-deps`; all archive hashes and the ordinary dependency closure remain
checked. It rechecks the installed target independently. The original lock,
manifest and approval are never rewritten. For later `installed --relocated`
checks, use the moved bundle and target interpreter; no reference is needed.

Final-URL resolution, relocation of those exact published wheels, and private
loopback candidate review are distinct procedures. This route is not offline
or bitwise build reproducibility: one ordinary dependency is an sdist whose
isolated build requirements are not all frozen. It grants no new publication
or provider authority.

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
[selected approval](../../alphahebe/integrations/diana/approval-public-1ae085fc2bbf.json).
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
