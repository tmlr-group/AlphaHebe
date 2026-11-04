# AlphaHebe

**Improve agent harnesses and models through measured, versioned experiments.**

AlphaHebe proposes bounded changes, measures their outcomes and retains or rejects
candidates using explicit acceptance rules. Standalone numeric jobs use Core and
Hebe; optional [AlphaDiana](https://example.invalid/private-reference) integration
provides independent harness evaluation and native capture. Every tested version
keeps its source/configuration, lineage and execution evidence.

[Install profiles](INSTALL.md) · [Ownership](docs/architecture/ownership.md) ·
[Offline example](#run-an-offline-optimization) ·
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

[INSTALL.md](INSTALL.md) is the current profile and dependency guide. The concrete
`626-training-cleanup` recipe below remains a historical approved combination for
its matching source and wheels; it does not qualify the local issue-69 candidate
or its new Diana pin. Use the final approved compatibility-register entry when
that candidate is delivered.

Use an isolated Python **3.12** environment for the recipes below. The default
installation uses independently built Alpha wheels from an approved combination;
cloning Hebe or initializing a Diana source checkout is not required to import
those packages. Private source/artifact access is still required to obtain the
approved artifacts.

In the approved AlphaCore checkout, `scripts/package_combination.py` and
`combinations/626-training-cleanup.json` define the controlled installation gate.
Use the manifest shipped with that reviewed checkout and its matching wheelhouse.
The previous `626-pre-server` and `626-package-boundary` manifests remain
available for exact historical reproduction. The new combination includes the
[training startup cleanup correction](docs/validation/issue-626-training-cleanup.md).
Use it only after its manifest is marked approved; pending validation is not an
approved installation target.
For ordinary Hebe evaluation, select Core, CLI, Diana and Hebe. The combination
tool checks those artifacts and exports constraints that bind every Alpha name;
unselected providers cannot fall back to a public-index package. Pip may fetch
ordinary third-party dependencies when provisioning the selected extras.

```bash
# Run from the approved AlphaCore checkout. Replace these absolute paths.
python scripts/package_combination.py validate combinations/626-training-cleanup.json \
  --wheelhouse /path/to/approved/wheelhouse \
  --packages alphacore,alphacore-cli,alphadiana,alphahebe \
  --report /path/to/validation.json
python scripts/package_combination.py export combinations/626-training-cleanup.json \
  --wheelhouse /path/to/approved/wheelhouse \
  --packages alphacore,alphacore-cli,alphadiana,alphahebe \
  --output /path/to/first-party.txt
python -m venv /path/to/fresh/environment
/path/to/fresh/environment/bin/python -m pip install \
  -c /path/to/first-party.txt 'alphahebe[cli,diana]'
/path/to/fresh/environment/bin/python -m pip check
/path/to/fresh/environment/bin/python -I -c \
  'from alphahebe.integrations.diana.provenance import verify_runtime; print(verify_runtime())'
```

Retain the validation report and the actual dependency snapshot for the chosen
Python/platform profile. Add a reviewed ordinary dependency lock with `-r` when
reproducing an existing environment. Additional extras such as `evox-native` go in
the same constrained pip command. This profile does not install Apollo or the GUI.
An API-only profile selects just `alphacore,alphahebe` and requests `alphahebe`.

The separate release gate installs and verifies all six artifacts with the
combination tool's `install` command, after their ordinary dependencies are
provisioned. See AlphaCore's `docs/package-combinations.md` for that full gate.
The canonical combination register is `docs/development/compatibility.md` in Core.

The base Hebe Python API requires Core, but does not require Diana, Apollo, Torch
or a command application. The optional `diana` extra declares the AlphaDiana
package and evaluation dependencies. User commands, including legacy
`python -m alphahebe...` forwards, require `cli` and the approved `alphacore-cli`
artifact; `dev` includes it for command compatibility tests. Select those extras
in the dependency profile without allowing a resolver to fetch substitute Alpha
packages from a public index. Version ranges express API compatibility; they do
not establish provenance.

Verified evaluation requires the Diana package to match Hebe's reviewed `pin.json`
and trusted source/wheel file anchor. A wheel needs no Git checkout. An intentional
Diana source installation must use a separate, clean checkout at that exact pin;
source installation is an explicit development option, not the default. See
[package provenance](docs/package-provenance.md) and
[dependency boundaries](docs/integration.md) for upgrades and replay rules.

The examples and configuration files below are source-checkout assets. Obtain the
Hebe checkout corresponding to the approved artifact to run them; no Diana Gitlink
is needed. The external `third_party/verl` pin remains separate and is needed only
for the optional training paths that document it.

Ordinary harness optimization does **not** require model-training engines or GPUs.
The [Learning migration plan](docs/learning-migration.md) describes the owned verl
and Megatron backends. Ordinary optimization does not require AlphaApollo; the
separate Apollo-native training path uses its public runtime port. Install training
providers only for the configured [model-learning path](docs/model_learning.md).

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

Include the `diana` and `evox-native` extras in the approved dependency profile
for the same environment, then verify the installed combination as described
above. This adds scientific dependencies without replacing the approved Alpha
wheels with editable checkouts.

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
path. Use a clean Hebe checkout and a separate development environment with the
`dev`, `diana`, `evox-native` and `gepa` dependency profile. Install the reviewed
Core, CLI and Diana artifacts before installing Hebe itself in editable mode;
resolve ordinary dependencies without replacing those first-party artifacts.
These test dependencies are not all required for Meta-Harness RSI:

```bash
# Ordinary profile dependencies and approved provider wheels are already installed.
python -m pip install --no-deps -e .
python -m pip check
python -m pytest tests -q -rs
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
python -m build
```

Use a clean build directory when making a wheel: stale build artifacts can package
deleted modules. Check installed/source parity before interpreting worker identity
mismatches. Follow the development skills referenced in [AGENTS.md](AGENTS.md).

Acceptance depends on actual final-version self-tests, not CI completion.
GitHub CI remains enabled. Its private source/artifact access is a separate
prerequisite; a successful local installation does not prove hosted credentials
are configured. Report CI failures separately and never paste credentials into
source, recipes, issues or chat.

## Related projects

The installation → runnable example → configuration → result/recovery navigation
is informed by [SkyDiscover](https://github.com/skydiscover-ai/skydiscover),
[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) and
[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve). They are related systems,
not AlphaHebe dependencies or claims of method/benchmark equivalence.

## License

[Apache-2.0](LICENSE). Third-party notices remain under [third_party/licenses](third_party/licenses/).
