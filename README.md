# AlphaHebe

**Improve agent harnesses and models through measured, versioned experiments.**

AlphaHebe proposes bounded changes, measures them through
[AlphaDiana](https://example.invalid/private-reference), and retains or
rejects each candidate using independent evaluation. Every tested version keeps
its source/configuration, lineage and execution evidence.

[Install](#install) · [Offline example](#run-an-offline-optimization) ·
[Real Circle Packing RSI](#run-source-level-rsi) ·
[Results](#inspect-results-and-versions) · [Documentation](#documentation)

## What can it improve?

| Surface | Current scope |
| --- | --- |
| Harness configuration | Explicit prompt and workflow configuration fields. |
| Harness source | Allowlisted application files, including workflow, context and tool implementations; not the installed agent SDK. |
| Models | SFT/GRPO through caller-bound checkpoints, sampling, trainers and evaluators. Hebe-owned verl training is optional. |
| Search | Pi-driven diagnosis and mutation, plus separate optional GEPA/ComBEE, TextGrad, SkillOpt and AFlow adapters and an OptimizeAnything frontend. |
| Experiment history | Immutable artifacts, execution receipts, independent promotion, export, restoration and controlled recovery. |

A method does not grant extra mutation or execution permissions. Optional method
adapters are **not** interchangeable values for every YAML `search.method`.
Use the [pipeline guide](alphahebe/pipeline/README.md) for agent-driven recipes
and the [method guide](docs/method-migration.md) for native optional integrations.

In a source-level RSI run:

1. Hebe reads public measurements and proposes changes to allowed harness files.
2. Diana runs an isolated copy of that candidate harness against the configured task.
3. The unchanged evaluator scores the generated solution; private evidence stays outside optimizer feedback.
4. Independent acceptance retains or rejects the candidate and exports the selected version.

Search improvement is not final promotion. A completed run may correctly return
`no_change`; a failed execution is not converted into a successful zero score.

## Install

Use a Conda environment with Python **3.12**. AlphaHebe and its pinned AlphaDiana
submodule are private: your GitHub account needs read access to both.

```bash
git clone https://example.invalid/private-reference
cd alphahebe
git submodule update --init --recursive alphadiana
conda create -n alphahebe python=3.12 -y
conda activate alphahebe
python -m pip install /path/to/reviewed/alphacore-0.1.0-py3-none-any.whl
python -m pip install /path/to/reviewed/alphacore_cli-0.1.0-py3-none-any.whl
python -m pip install --config-settings editable_mode=compat -e './alphadiana[agents]'
python -m pip install -e '.[dev,diana]'
```

Install the reviewed AlphaCore artifact from the matching four-project build;
the similarly named public index package is not this project's Core. The
explicit Diana editable mode makes its nested package importable ahead of the
repository-root directory. Execution verifies its exact Git revision, clean
state and trusted file hashes. A Diana wheel built from the same pin is also
accepted when every installed package file matches Hebe's reviewed anchor and
its distribution RECORD. Do not replace either dependency with a floating
PyPI/Git install. See [package provenance](docs/package-provenance.md).
For an existing clone, update the pinned submodule before reinstalling it.
See [dependency boundaries](docs/integration.md) for upgrades and old
`third_party/alphadiana` checkouts.

The base Python API requires Core mechanisms but does not install a command
application. User commands, including legacy `python -m alphahebe...` forwards,
require the `cli` extra and the matching reviewed `alphacore-cli` artifact.
The `dev` extra includes that dependency because command compatibility tests
exercise the real application. For a complete approved wheelhouse containing
the recorded Alpha artifacts and their third-party dependencies, install with:

```bash
python -m pip install --no-index --find-links /path/to/reviewed/wheelhouse 'alphahebe[cli,diana]'
```

Use the combination recorded in Apollo's compatibility document; version ranges
express API compatibility and do not establish package provenance.

Ordinary harness optimization does **not** require model-training engines or GPUs.
The [Learning migration plan](docs/learning-migration.md) describes the owned verl
and Megatron backends; AlphaApollo is not a runtime dependency.
Install those only for the separately configured [model-learning path](docs/model_learning.md).

## Run an offline optimization

Start here to check installation without a model account, GPU or paid API:

```bash
PYTHONPATH=. python examples/offline_source.py --output runs/offline-source
python -m alphahebe.runs runs/offline-source/history inspect offline-source
```

Use a new output directory. This constructed fixture exercises real Diana
execution, a bounded source edit, separate promotion and durable export. It is
not a scientific benchmark or evidence that a live model can solve a task.
Its trusted Python subprocess path is not the isolated source sandbox below.

## Run source-level RSI

This example runs **Codex sign-in + GPT-6-luna medium + Pi + Diana** on original
square Circle Packing, with one source-level Meta-Harness iteration.
It needs no local GPU. Native `runtime=process` requires Linux for reliable
detached-process cleanup. On macOS, use an independently validated Linux runtime;
the process adapter rejects the unsupported host rather than claiming isolation.

### 1. Prepare your runtime and login

Install the scientific dependencies in the same environment:

```bash
python -m pip install -e '.[diana,evox-native]'
```

Install Node.js **>=22.19** and pnpm, then follow the
[pinned Pi runtime setup](docs/pi-native-program-recipes.md#first-time-setup).
It copies the packaged lockfiles into your own runtime directory and installs
Pi **0.85.1** before the experiment. Trials never install dependencies.

Use your own existing, entitled Codex login. The YAML references its auth file,
not token values. Both optimizer and target must explicitly declare their Node,
SDK and auth-file paths. If needed, set a credential-free `http_proxy` in both
model roles; shell proxy settings are not inherited. Account entitlement and
runtime compatibility are checked during execution, not by YAML compilation.

Python owns the CLI and evaluation orchestration; Node is still required because
Pi and the editable harness application run JavaScript. The same command selects
macOS Seatbelt or Linux bubblewrap + seccomp isolation. Linux requires `bwrap`,
`cc`, runtime `libseccomp.so.2` and permitted host namespaces; missing prerequisites
fail preflight rather than falling back to unisolated execution. Linux x86_64 and
macOS have been exercised; Windows is unsupported. Homebrew runtimes with external
formula dylibs remain unvalidated. See the [Linux validation and prerequisites](docs/pi-linux-source-validation.md).

### 2. Prepare the original benchmark

From the repository root, obtain a clean pinned SkyDiscover checkout and generate
the catalog without contacting a model:

```bash
git clone https://github.com/skydiscover-ai/skydiscover.git ../skydiscover
REVISION=$(git -C ../skydiscover rev-parse HEAD)
git -C ../skydiscover checkout --detach "$REVISION"
python examples/prepare_evox_native.py \
  --repository ../skydiscover \
  --revision "$REVISION" \
  --task circle_packing_square \
  --output benchmark-assets/evox/catalog.json
```

The clone is an explicit asset download. Preparation checks provenance and hashes;
it does not execute the seed or verifier. The catalog must be new. This helper
currently prepares only `circle_packing_square`; other tasks require their own
[complete catalog bindings](docs/pi-native-program-recipes.md#prepare-original-circle-packing-assets).
The exact revision is mandatory, but no particular SkyDiscover commit is required.
The recorded validation used `0d932b690670a7e544388ad362e9876c8bd256a0`;
check out that commit before setting `REVISION` only when reproducing that result.
Another clean revision must still pass the same interface, asset and dependency checks.

### 3. Create the initial harness snapshot

Copy the application modules to a **new workspace outside this checkout**:

```bash
mkdir -p ../workspaces/pi-source-harness
cp examples/pi_harness/*.mjs ../workspaces/pi-source-harness/
git -C ../workspaces/pi-source-harness init
git -C ../workspaces/pi-source-harness add .
git -C ../workspaces/pi-source-harness commit -m "Seed Pi source harness"
git -C ../workspaces/pi-source-harness rev-parse HEAD
```

Configure your Git author before committing. Keep that workspace clean at the
printed revision. Hebe snapshots it into its artifact store; trials do not edit
the active workspace or installed Pi SDK.

### 4. Configure and launch

Edit [the source recipe](examples/pipelines/pi-source-program.yaml):

- Replace `candidate.options.revision` with the commit printed above.
- Verify the workspace, catalog, both model bindings and your runtime/auth paths.
- Choose a new `run.id` and `run.output` for each independent experiment.

The key controls are:

```yaml
models:
  optimizer:
    provider: openai-codex
    model: gpt-6-luna
    thinking_level: medium
    timeout_seconds: null       # No optimizer-session total deadline.
    request_timeout_seconds: 180
candidate:
  kind: source
  options:
    mutable_files: [main.mjs, workflow.mjs, context.mjs, tools.mjs, prompts.mjs]
search:
  method: meta-harness
  iterations: 1
  max_trials: 6
  max_tool_calls: 96
acceptance:
  promotion: independent
```

This is an excerpt, not a replacement for the complete recipe. Source mode edits
JS/MJS application files; TypeScript and Pi SDK changes are not supported here.

```bash
python -m alphahebe.pipeline examples/pipelines/pi-source-program.yaml --validate
python -m alphahebe.pipeline examples/pipelines/pi-source-program.yaml
```

`--validate` compiles configuration **without** loading assets, credentials or
models. It does not prove that execution will succeed. The second command starts
real model calls and evaluation.

The optimizer session has no total deadline, but individual request, harness,
evaluation, native-program, trial/tool-count and memory/disk limits still apply.
The example is one iteration, not an unlimited campaign. Keep the foreground
session open for interactive runs; use the
[host-owned lifetime guidance](docs/pi-source-program-recipes.md#long-runs-and-host-owned-lifetime)
for work that must survive terminal or chat-session closure. Do not use an
external `timeout 900` wrapper to recreate an unintended total deadline.

See the [macOS real-run validation](docs/pi-codex-stream-validation.md) and
[Linux validation](docs/pi-linux-source-validation.md) for measured execution,
source changes, original-verifier scoring and recovery checks. These are engineering
checks, **not demonstrated optimization gains or runtime guarantees**.

## Inspect results and versions

For the source recipe's default run ID/output:

```bash
python -m json.tool runs/pi-source-circle-rsi/result.json
python -m alphahebe.runs runs/pi-source-circle-rsi/history inspect pi-source-circle-rsi
python -m alphahebe.runs runs/pi-source-circle-rsi/history history pi-source-circle-rsi
```

| Output | Meaning |
| --- | --- |
| `result.json` | Completion, search selection and independent acceptance outcome. |
| `selected.json` | Final selected canonical version/digest, not merely the last proposal. |
| `selected/manifest.json`, `payload.bin` | Portable export of the selected artifact. |
| `history/` | SQLite lifecycle records, content-addressed versions and evaluation receipts. |
| `private/` | Raw execution and evaluator evidence; do not publish or feed it to optimizers. |

A portable source export is not automatically an executable checkout. Use a
version ID from the inspection output to reconstruct files into a new directory:

```bash
python -m alphahebe.runs runs/pi-source-circle-rsi/history \
  materialize VERSION_ID runs/materialized-harness
```

Materialization does not change the current-version pointer. Manual restore,
scientific promotion and starting a new run are separate actions; see
[version history and rollback](docs/alphahebe/version-history.md).

## Resume and change experiments

Set `run.resume: true` in the same YAML and use the same pipeline command.
Keep the original run ID/output, source, assets, model/effort, runtime and budgets.
A sealed completed run returns its saved result without repeating model calls or
evaluations. Uncertain dispatches require reconciliation, not silent resampling.
Automatic model-training resume is unsupported.

For a different benchmark, model, search budget or initial harness, use a new
run ID/output. Relative paths belong to the YAML directory; `~` belongs to the
invoking user. Do not edit the source, dependencies or configuration of an active
experiment.

## Documentation

| Topic | Guide |
| --- | --- |
| Unified YAML and ownership of each setting | [Pipeline](alphahebe/pipeline/README.md) |
| Native configuration-based Pi optimization | [Native recipes](docs/pi-native-program-recipes.md) |
| Source authority, isolation, long runs and recovery | [Source recipes](docs/pi-source-program-recipes.md) |
| Extending to other target systems | [Integration boundaries](docs/integration.md), [target workspaces](docs/alphahebe/target-workspace.md) |
| Optional GEPA/ComBEE, OptimizeAnything, TextGrad, SkillOpt and AFlow | [Method guide](docs/method-migration.md), [capability matrix](docs/migration.md) |
| SFT/GRPO and caller-bound training backends | [Model learning](docs/model_learning.md), [diagnosed learning](docs/alphahebe/diagnosed-model-optimization.md) |
| Unified baseline experiments: none, SFT, GRPO, GEPA and Meta-Harness | [Baseline entrypoint](docs/baselines.md) |
| Measurement and benchmark adapters | [Measurement agent](docs/measurement-agent.md), [benchmarks](docs/benchmarks.md) |
| Agent-driven strategies and existing container examples | [Agent optimization](docs/alphahebe/agent-driven-optimization.md), [native harnesses](docs/native-harness.md) |
| Versions, replay and restoration | [History](docs/alphahebe/version-history.md), [search recovery](alphahebe/optimizer/README.md) |
| Runtime evidence and known limits | [macOS stream/run validation](docs/pi-codex-stream-validation.md), [Linux validation](docs/pi-linux-source-validation.md), [portability ledger](docs/pi-native-portability-validation.md) |
| Code ownership and development rules | [Module map](alphahebe/README.md), [AGENTS.md](AGENTS.md) |

The legacy container-based examples remain separate workflows; their deployment
requirements are not requirements for this native quickstart.

## Develop

The full regression suite also exercises the pinned optional GEPA/classification
path. From a clean Git checkout with the Conda environment active, install its
test dependencies first; these are not additional requirements for Meta-Harness RSI:

```bash
python -m pip install -e '.[dev,diana,evox-native,gepa]'
python -m pytest tests -q -rs
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
python -m build
```

Use a clean build directory when making a wheel: stale build artifacts can package
deleted modules. Check installed/source parity before interpreting worker identity
mismatches. Follow the development skills referenced in [AGENTS.md](AGENTS.md).

Acceptance depends on actual final-version self-tests, not CI completion.
GitHub CI remains enabled; missing `ALPHADIANA_READ_TOKEN` only prevents the private
dependency checkout in CI, not an authorized local installation. Never paste
credentials into source, recipes, issues or chat.

## Related projects

The installation → runnable example → configuration → result/recovery navigation
is informed by [SkyDiscover](https://github.com/skydiscover-ai/skydiscover),
[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) and
[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve). They are related systems,
not AlphaHebe dependencies or claims of method/benchmark equivalence.

## License

[Apache-2.0](LICENSE). Third-party notices remain under [third_party/licenses](third_party/licenses/).
