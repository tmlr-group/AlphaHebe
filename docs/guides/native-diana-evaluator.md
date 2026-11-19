# Run Hebe with the verified Diana evaluator

Use this profile to check a fresh offline install, Diana exact-match scoring
through Hebe's worker, and native token capture from a tiny local CPU model. The
two exercises use synthetic inputs. The sampling exercise runs two identical
plans with two tasks, three samples per task and at most four new tokens per
sample.

## Install from the published wheel bundle

Use the [approved wheel bundle](https://example.invalid/private-reference)
and verify its checksums. Set `ALPHA_MANIFEST` to the matching approved
manifest and `ALPHA_WHEELHOUSE` to its extracted `wheels/` directory.
Set `ALPHA_CORE_CHECKOUT` to the reviewed AlphaCore checkout, then select
this profile and run **Install the selected profile** from its
`docs/getting-started.md` in the same Bash shell.

```bash
alpha_packages=alphacore,alphacore-cli,alphadiana,alphahebe
alpha_requirements=('alphahebe[dev,diana,apple-metal-sft]')
```

Set `hebe_checkout` to the absolute path of the Hebe revision recorded in the
manifest for the example and test files. Set `run_root="$quick_root"`,
`python="$VIRTUAL_ENV/bin/python"` and export `HF_HUB_OFFLINE=1`. Continue to
[Verify the installed provider](#verify-the-installed-provider). For a
disconnected installation, provision the ordinary Python dependencies in the
uv cache ahead of time.

## Prepare the earlier CI bundle

The [earlier validation record](../validation/2026-11-15-native-diana-evaluator.md)
records the missing archive for this separate profile. Use these steps to
reproduce that exact manifest when its archived artifacts are available.

Obtain the complete `shared-runtime-20261114-hebe-ci` bundle. It contains
`manifest.json`, `package_combination.py`, and the six wheel files listed in
[the CI manifest](../../artifacts/ci-combination.json). The local
[registry descriptor](../../artifacts/ci-registry.json) pins the bundle manifest
and validator bytes. For the Diana wheel, check the `packages.alphadiana` entry.
The recorded revision is `b4d56a53f4a7a0ae025c9728d74dd746e35cfa2c` and the archive
SHA-256 is
`9efde59a6683b235e3e996e057722b9a4463d52ea240692220c8824a20dbb5fd`.

Use Bash, uv, Python 3.13 with venv support on macOS arm64, and a uv cache already
populated for that interpreter and platform. The commands use the bundle for the
Alpha wheels and uv's offline cache for build and ordinary Python dependencies.
The Hebe source supplies the tests and sampling example. The `apple-metal-sft`
extra supplies pinned Torch and Transformers for this profile. The sampling
example runs on CPU.

From the Hebe checkout, set `ALPHAHEBE_ARTIFACT_BUNDLE` to the absolute bundle
path and run the blocks in the same Bash shell.

```bash
set -euo pipefail
hebe_checkout="$(pwd -P)"
run_root="$(mktemp -d "${TMPDIR:-/tmp}/hebe-native-diana.XXXXXXXX")"
: "${ALPHAHEBE_ARTIFACT_BUNDLE:?Set the absolute path to the approved bundle}"
export UV_OFFLINE=1 HF_HUB_OFFLINE=1

python3 scripts/fetch_artifacts.py \
  --manifest artifacts/ci-combination.json --registry artifacts/ci-registry.json \
  --bundle "$ALPHAHEBE_ARTIFACT_BUNDLE" --output "$run_root/full-bundle" \
  --packages alphacore,alphacore-cli,alphacore-gui,alphaapollo,alphadiana,alphahebe

python3 scripts/fetch_artifacts.py \
  --manifest artifacts/ci-combination.json --registry artifacts/ci-registry.json \
  --bundle "$run_root/full-bundle" --output "$run_root/providers" \
  --packages alphacore,alphacore-cli,alphadiana --candidate alphahebe

python3 -m venv "$run_root/env"
python="$run_root/env/bin/python"
uv pip install --python "$python" --constraint "$run_root/providers/constraints.txt" \
  -e '.[dev,diana,apple-metal-sft]'
"$python" -m pip check
"$python" -m pip list --format=json > "$run_root/packages.json"
```

The first fetch checks the entire bundle and writes `full-bundle/receipt.json`.
The second writes `providers/receipt.json` and absolute local constraints for
the three selected providers. Both receipts must report `status: prepared` and
`transport: offline`. Check that the second receipt records
`candidate_override: alphahebe` and that `pip check` reports
`No broken requirements found.` The candidate checkout supplies Hebe's current
pin and trust anchor. The Hebe wheel listed in this combination carries an
earlier Diana pin.

## Verify the installed provider

Run the evaluator from a fresh working directory with the same interpreter
that will launch its workers. Keep this Bash session for scoring and sampling
so `pipefail` preserves validation failures when `tee` saves the logs.

```bash
set -o pipefail
mkdir "$run_root/work"
cd "$run_root/work"

"$python" -I - <<'PY' | tee "$run_root/runtime-provenance.json"
import json
from importlib.metadata import distribution

from alphahebe.integrations.diana.provenance import verify_runtime

runtime = verify_runtime()
assert runtime["mode"] == "verified" and runtime["installation"] == "wheel", runtime
origin = json.loads(distribution("alphadiana").read_text("direct_url.json"))
print(json.dumps({"runtime": runtime, "diana_origin": origin}, indent=2))
PY
```

Check the commit in `runtime-provenance.json` against the manifest and
`alphahebe/integrations/diana/pin.json`. The provenance check verifies the
installed files and RECORD against Hebe's independent trust anchor. The
bundle receipt verifies the full wheel archive SHA-256. Keep both forms of
evidence with the results.

## Run exact-match scoring and native sampling

Run the existing source-submission test for scoring and the model sampling
example for native token capture.
Check each command's exit status before continuing.

```bash
"$python" -I -m pytest --import-mode=importlib -q -ra \
  --basetemp "$run_root/scoring" \
  "$hebe_checkout/tests/integration/diana/test_source_submission.py::test_source_submission_reaches_real_diana_scorer" \
  | tee "$run_root/scoring.log"

"$python" -I "$hebe_checkout/examples/model_opt_methods/verify_sampling.py" \
  "$run_root/sampling" | tee "$run_root/sampling.log"
```

| What to check | Success criteria and evidence |
| --- | --- |
| Exact-match scoring | The test passes. It submits a known program as text and a changed version to verified Diana workers, checks scores `1.0` and `0.0`, and replays the successful execution. Read the worker `result.json` files under `scoring/test_source_submission_reaches*/evidence/` and `replayed/`. |
| Native sampling | `sampling/evidence.json` reports `status: passed`, six samples, identical repeated samples and maximum log-probability error below `1e-6` against the locally loaded model. The report counts captured response tokens. The tiny checkpoint is under `sampling/baseline/` and the per-call worker records are under `sampling/private/`. |
| Evaluation validity | A zero reward is a valid score when the prediction differs from the gold answer. Check the reported sample count, validity fields and worker logs before accepting the run. The profiles here exercise evaluation and capture on synthetic data. |

Preserve the two fetch receipts, `packages.json`, `runtime-provenance.json`,
`scoring.log`, `sampling/evidence.json`, and the private worker records. Worker
records can contain workload inputs or generated text. Handle them under the
workload's access rules.

## Troubleshoot by stage

| Symptom | Where to look |
| --- | --- |
| Fetch reports a missing regular file | Check `ALPHAHEBE_ARTIFACT_BUNDLE/wheels/` for the manifest's exact filename. A bundle prepared for the Core/CLI subset may omit Diana. |
| Fetch reports `wheel hash mismatch` or a manifest/validator mismatch | Compare the bytes to the CI manifest and registry descriptor. Match the checked-in manifest to its bundle. Even an identical version and source revision can produce a different wheel archive. |
| Offline resolution reports an unavailable ordinary package | Check uv's cache, Python version and architecture. Populate the cache for the same profile before repeating the offline install. Check `providers/constraints.txt` when the error names a first-party package or `.not-selected`. |
| `verify_runtime` rejects an import | Run the `-I` probe with the environment's Python. Check the installed wheel origin, RECORD, Hebe pin and trust anchor. The current Hebe checkout owns this evaluator profile. |
| The invoker passes preflight but the worker reports identity drift | Read the specific `worker.log` beside the attempted `result.json`. Check that the worker uses the intended Python and sees the same Hebe, Core and Diana installations. |
| macOS reports a native ownership capability probe failure | Check whether the harness is running under nested sandbox restrictions. Native process harnesses require the host ownership probe to pass. |
| Sampling fails or the repeat differs | Read `sampling.log` and the private worker logs. Compare the frozen task IDs, checkpoint policy and dependency versions. Start each retry in a fresh output directory. |

[Read the 2026-11-15 scoring, sampling and bundle verification results](../validation/2026-11-15-native-diana-evaluator.md).
