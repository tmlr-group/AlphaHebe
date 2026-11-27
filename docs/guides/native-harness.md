> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Native Pi and DeepSeek Harness optimization

Both harnesses execute through the pinned AlphaDiana Runner. Rootless Podman
remains the default; trusted host tasks can select `runtime: process` explicitly.
AlphaHebe retains source/configuration artifacts, search feedback,
independent promotion and replay history. No Pi or DeepSeek runtime is imported
by Hebe core. Harbor/TB2 and benchmark-specific patch scoring are outside this
integration's scope.

## Runtime preparation

### Host process execution

Install the approved independent Hebe and Diana wheels as described in the
[installation guide](installation.md). Select the `cli`, `diana`, `ale-bench`,
`evox-problems` and `gepa` dependencies required by the intended recipe in its
reviewed execution profile; do not substitute a floating provider version.
The source examples require the corresponding Hebe checkout, but no Diana
submodule. The older PR #15 branch instructions in the
[process smoke guide](../development/process-smoke-guide.md) are historical validation context.

Only model training needs the [external pinned verl checkout](verl-installation.md).
Install it outside the Hebe source tree in the selected trainer environment;
harness evaluation and optimization do not need that engine.

Native `runtime: process` requires the supported Linux process-isolation profile.
The Darwin adapter refuses unsupported detached-process cleanup; a macOS install
alone does not establish this execution capability. Use a separately validated
Linux runtime where required.

Install the host harnesses separately in caller-owned environments. Use an
installed Node runtime compatible with Pi (Node 22 or newer for this profile):

```bash
npm install --prefix /absolute/host/pi --no-audit --no-fund \
  @earendil-works/pi-coding-agent@0.85.1
/absolute/sdk-env/bin/python -m pip install \
  deepseek-harness-sdk==0.1.2rc1 deepseek-harness-runtime-bin==0.1.2rc1
mkdir -p /absolute/host/processes
chmod 700 /absolute/host/processes
```

Keep the existing benchmark, model, endpoint, credentials and algorithm settings.
For ordinary arms, remove `harness.image`/`harness.image_env` and set:

```yaml
harness:
  name: pi
  config:
    runtime: process
    pi_bin: /absolute/host/pi/node_modules/.bin/pi
    process_root: /absolute/host/processes
```

For DeepSeek, use `name: deepseek_harness` and replace `pi_bin` with
`dsh_python: /absolute/sdk-env/bin/python`; never declare both executables.
For SFT/GRPO, put these same fields in `training.harness_config`, remove its
`image`, retain `inference_python`, and select `training.harness: hebe_pi` or
`hebe_deepseek`. Both interpreters must load the same Hebe code and Diana pin.

Run through the existing `scripts/run_baseline.py` entry, with a fresh output per
arm. See the [process smoke guide](../development/process-smoke-guide.md) for template migration,
two-step budgets and the benchmark checklist. A process workspace is not an OS
permission sandbox: the CLI, SDK and tools retain the caller's host permissions.
Use trusted tasks and candidates. Host dependencies must be versioned and
recorded; the executable path alone is not a complete dependency fingerprint.
ALE and individual EvoX verifiers may still require Docker even though the
harness itself does not. The current custom arithmetic runs do not establish
official ALE/EvoX/HLE acceptance.

### Podman execution

Install the approved Hebe/Diana wheels as described in [Installation](installation.md). For this
source-based image build, explicitly provide a separate trusted Diana checkout
whose clean revision matches Hebe's packaged pin. The build recipe is provider
source material, not a path inferred from the installed Python package or Hebe's
working directory:

```bash
DIANA_SOURCE=/absolute/path/to/trusted/AlphaDiana
podman build -t localhost/diana-native:1 \
  -f "$DIANA_SOURCE/alphadiana/harness/_internal/deploy/Containerfile" \
  "$DIANA_SOURCE/alphadiana/harness/_internal/deploy"
podman image inspect localhost/diana-native:1 --format '{{.Id}}'
```

Use the full `sha256:<64 hex>` content ID as `--image`, never a tag. Execution
requires that exact image already be installed and will not pull a substitute.
Preserve the image with the experiment: rebuilding from the recipe is not a
promise of an identical digest (Debian system packages resolve at build time).
The recipe fixes the Node base digest, Pi 0.85.1 and npm lock, DeepSeek SDK/runtime
0.1.2rc1 and Python wheel hashes. Extra plugin dependencies require a separately
built, fixed image; the integration never installs candidate dependencies during evaluation.

## Constructed optimization example

```bash
python tests/fixtures/native_harness.py --agent pi --kind source \
  --image sha256:<image-id> --fixture --output runs/pi-source
python tests/fixtures/native_harness.py --agent deepseek_harness --kind source \
  --image sha256:<image-id> --fixture --output runs/deepseek-source
```

Repeat with `--kind config` and fresh output directories for system-prompt
optimization. The example uses a constructed one-trial search method. Its
optional deterministic HTTP fixture directs the **actual harness** to execute a
shell tool and read a candidate-generated marker. It is not a model-quality or
optimizer-quality benchmark. The configuration variant changes a prompt; the
source variant changes an actual Pi extension or DeepSeek plugin.

Use `--api-base`, `--model`, and `--credential-env OPENAI_API_KEY` instead of
`--fixture` to bind a compatible deployed model. The example checks its specific
constructed task; a stochastic model need not improve or follow its instructions.
Never put credential values into the template or candidate files.

Every successful demonstration records one search execution, separate baseline
and candidate promotion evaluations, a promotion decision, three source/config
versions, and an export in `selected/`. The source checkout is created temporarily
and removed before the example returns; its contents survive in CAS.

## Programmatic binding

Configuration targets use `ConfigurationArtifactAdapter` and `DianaExecutor`.
Allowlist only the intended prompt/generation parameters. Runtime, model endpoint,
image, credentials and scoring configuration are fixed evaluation inputs.

Source targets use `SourceArtifactAdapter` plus `HarnessSourceDianaExecutor`:

```python
executor = HarnessSourceDianaExecutor(
    private_output,
    evaluation_envelope,
    materializer=source_adapter.materializer,
    agent={
        "name": "pi",  # or deepseek_harness
        "version": "immutable-model-deployment-v1",
        "config": {
            "image": image_id,
            "model": model_name,
            "api_base": endpoint,
            "system_prompt": "Solve the task using available tools.",
        },
    },
    entrypoint="candidate.ts",
)
```

The source policy permits only whole-file replacements of explicitly selected
`.ts`, `.js` or `.mjs` sources. Package manifests, dependency locks, entrypoint
selection and build/launch settings are fixed. The full retained source tree and
modes are persisted. Candidates load through Pi's explicit extension option or a
DeepSeek local-module patch in the fixed `sdk-minimal` profile. Relative sibling
modules and preinstalled runtime dependencies are supported.

The original checkout is never mounted. Each task/sample gets independent
workspace, HOME, session and container state. Only problem and public attachments
enter the solver, with attachments under `/work/attachments`. Ground truth stays
with the native scorer. Credentials enter via container stdin, not command args.
Containers do not mount host checkouts, evaluator output or the Podman socket.
Networking permits the configured model service; it is not an egress filter.

## Replay and failure semantics

```bash
python -m alphahebe.integrations.diana.runtime.replay \
  runs/pi-source/history EXECUTION_ID PRIVATE_PROMOTION_ENVELOPE \
  --output runs/pi-source/private/replay --key replay-1
```

Native container source replay does not use `--trust-source`. It reconstructs
from CAS, selects the recorded native executor and checks exact code, dependency,
image, source policy, agent binding and dataset identity. Temporary host paths and
container names are not replay identity. A new key creates a linked record;
existing keys are rejected rather than duplicated. Search and promotion authority
remain distinct; protected evidence references are not exposed by public history.

Replay still requires the original model endpoint, credentials and fixed image.
The convenience `--fixture` server stops with the example. For standalone replay,
start `python -m alphadiana.testing.native_model_fixture --port 8765` separately
and pass `--api-base http://host.containers.internal:8765/v1` to the example.
Keep it running for replay (or restart on that same port). Integration tests keep
the service alive around both execution and replay. Source reconstruction does not promise stochastic numeric equivalence.

Malformed native output, missing final answers, failed model/plugin execution,
unsupported runtime settings remain evaluation errors. An evaluator-enforced
native task deadline produces a completed, scored-zero sample, matching Diana
policy; provider, container-creation and outer-worker failures remain errors. Agent
teardown removes only that agent's own containers. The Hebe parent also cleans
execution-labelled containers after worker termination, including worker timeout.
Unavailable token/call measurements remain marked unavailable.

## Validation

```bash
ALPHADIANA_NATIVE_IMAGE=sha256:<image-id> \
  python -m pytest tests/integration/diana/harnesses/test_native_harness.py -q
ALPHADIANA_NATIVE_IMAGE=sha256:<image-id> \
  python -m pytest tests -q -rs
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
```

Without `ALPHADIANA_NATIVE_IMAGE`, real container tests explicitly skip. Delivery
requires running them on final commits, plus clean installation and exact pin
provenance checks. GitHub CI remains enabled and its status is reported separately.

## Live API and public benchmark smoke

Live acceptance complements the deterministic fixture. Supply a credential by
its environment variable name to the constructed example, run all four
agent/kind combinations, and replay each selected execution while the same model
endpoint and image remain available. For rate-limited live services, use
`--evaluation-pause 30 --task-timeout 300` to pace the three evaluations and
allow for live service latency (the default task timeout is 90 seconds). Space
standalone replays similarly. The sample prompts explicitly identify
`/work`; a model must not infer a different workspace from a tool description.

`examples/integrations/native_benchmark_smoke.py` runs the first two rows of a local AIME
parquet snapshot through Diana's native AIME loader and numeric scorer:

```bash
python examples/integrations/native_benchmark_smoke.py --agent pi \
  --dataset /path/to/pinned-aime-parquet-directory \
  --image sha256:<image-id> --api-base https://example.invalid/model-service \
  --model deepseek-chat --credential-env SJTU_API_KEY \
  --output runs/pi-aime-live
```

Repeat for `deepseek_harness` with a fresh output directory. Freeze and record the
source dataset revision before downloading; the smoke records parquet SHA256,
row indices, runtime identity, task rewards and failure status. It requires both
tasks to complete with valid scores; accuracy is reported separately and is not
a statistical benchmark estimate. `--task-timeout` sets a bounded per-task budget
(default 300 seconds); the evaluator deadline includes both tasks and cleanup.
Private result files contain the native task
IDs, dataset digest and scorer evidence. Keep them outside exported artifacts.

Issue #1 live acceptance uses `HuggingFaceH4/aime_2024` revision
`2fe88a2f1091d5048c0f36abc874fb997b3dd99a`, file
`data/train-00000-of-00001.parquet`, rows 0 and 1. Live examples run sequentially
with bounded timeouts; respect the model service's request limits. Credentials
must not appear in commands, checked-in files or public evidence.


Disposable source exports explicitly allow the container to read all retained
files and traverse nested directories under restrictive host umasks; original
workspaces and source executable modes are preserved. Native model-token-limit
answers are scored normally. Reported DeepSeek usage reaches execution cost
without counting streaming duplicates, and both harnesses persist linked tool
calls/results plus separate raw native events.
