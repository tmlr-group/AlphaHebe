# <img src="docs/assets/alphahebe-logo.png" alt="" width="44" align="absmiddle"> AlphaHebe

AlphaHebe optimizes agent harnesses and models using task feedback.

- **Harness and model optimization.** Supports prompts, skills, workflows, code and checkpoints.
- **Measured search.** Compares candidates within a compute budget.
- **Recoverable history.** Retains versions, scores and lineage; supported runs can resume.

[Quickstart](docs/guides/quickstart.md) · [Methods](docs/reference/methods.md) · [Documentation](docs/README.md)

## Improvement lifecycle

The model/agent runtime performs inference; Hebe handles steps **1–4**.

![Model/agent Run produces trajectories and feedback. Hebe owns 1 Diagnose, 2 Propose, 3 Evaluate and 4 Select. The selected version returns to Run; history is saved throughout.](docs/assets/improvement-lifecycle.svg)

[Lifecycle details](docs/architecture/ownership.md) · [History and recovery](docs/guides/history-and-recovery.md)

<details>
<summary>Lifecycle responsibilities and evidence boundaries</summary>

**Bounded improvement of agent harnesses and model checkpoints using task feedback.**

AlphaHebe proposes and evaluates candidate changes, retains their evidence and
records which version was selected. Its optimization targets include prompts,
skills, workflows, source artifacts and model weights. Fixed recipes and bounded
agent-driven workflows share versioned artifacts, budgets and durable history.
The outcome can be an improved candidate or a decision to retain the baseline.

Model/agent inference is **Run**, outside Hebe's four improvement stages.
Hebe consumes the admitted task feedback, proposes changes, measures candidates
and selects a version. The selected harness or checkpoint returns to Run.



A run configuration binds the objective, initial artifact, editable scope,
method, task population, evaluator and compute limits before improvement begins.

| Stage | Responsibility | Recorded result |
| --- | --- | --- |
| **1. Diagnose** | Interpret the task feedback admitted for the selected method. | Evidence and constraints for the next proposal. |
| **2. Propose** | Edit a prompt, skill, workflow or source artifact, or dispatch an authorized model update. | A candidate version or checkpoint with its parent and mutation scope. |
| **3. Evaluate** | Measure the exact candidate through the bound evaluator. | Execution status, scores and cost, with failed or uncertain outcomes kept distinct. |
| **4. Select** | Compare admitted evidence and choose the next parent or final result. | A selection decision or retention of the incumbent. |

History and budget accounting span the loop. Protected promotion, when configured,
checks the frozen candidate with its separate workload. An independent audit is
a separately authorized operation; protected observations do not become proposal
feedback. A successful execution or checkpoint reload alone does not show an
improvement in task quality.

[Lifecycle responsibilities](docs/architecture/ownership.md) ·
[History and recovery](docs/guides/history-and-recovery.md)

</details>

## How it fits together

| Component | Responsibility |
| --- | --- |
| **AlphaHebe** | Artifact/model optimization, training semantics, candidate selection, promotion and history. |
| **AlphaCore** | Shared identity, storage, process/execution mechanisms and command frontends. |
| **AlphaDiana** | Selected benchmark execution, evaluation/scoring and native sampling integrations. |
| **AlphaApollo** | Task solving; optional completed-trajectory input and separately selected tools for fixed Pi. |

Providers are optional until a selected operation needs them. Harness optimization
does not require Apollo, and model training can consume an already prepared batch
without starting a task-solving or evaluation provider.

### Optimize a harness

A recipe binds a baseline prompt, skill, workflow configuration or source entry
point, together with the exact changes the optimizer may make. Hebe materializes
candidate versions and sends them to the selected evaluator. Public search
feedback informs the next proposal; the recorded selection identifies the
candidate and measurements behind the decision.

For Diana-backed routes, the adapter binds the harness/model and evaluator
configuration. Source/workflow edits remain bounded by their declared files or
mutable paths. The model endpoint, benchmark assets and native runtime are
prepared separately; an example script does not install or authorize them.

[Text optimization](docs/guides/text-optimization.md) ·
[Harness and provider integrations](docs/guides/integration.md) ·
[Configuration and budgets](docs/reference/configuration.md)

### Train a model

A model update binds the checkpoint, authorized data, algorithm and selected
training backend. Native trajectory batches preserve original tokens, masks,
policy/tokenizer/template identities and the behavior evidence required by the
algorithm. SFT supervision, complete on-policy groups and DPO preference data
have different contracts.

```text
Authorized trajectories / preferences
  → validated training data
  → selected Hebe method and training backend
  → checkpoint and training receipt
  → independent evaluation and selection
```

The optional Apollo adapter receives completed native trajectories and
caller-authorized scores. Diana can supply selected sampling/evaluation routes.
Standard native SFT/GRPO execution uses the admitted verl backend; Megatron has
separate pretraining/conversion entry points, and Apple Silicon SFT has its own
explicit profile. These routes are not interchangeable fallbacks.

Verification distinguishes numerical parameter changes, checkpoint reload and
held-out task quality. Rejected candidate exports remain distinct from the
selected checkpoint and preserved baseline.

[Model learning](docs/guides/model_learning.md) ·
[Training data and rationale](docs/guides/training-rationale.md) ·
[verl installation](docs/guides/verl-installation.md)

## Method families

| Optimization target | Methods and scope |
| --- | --- |
| Prompts and skills | GEPA/ComBEE, TextGrad and SkillOpt, with method-specific feedback and mutation contracts. |
| Workflow configuration and source | AFlow for admitted workflow settings; Meta-Harness for a declared source entry point. |
| Model weights and checkpoints | SFT, DPO, GRPO, CoDaPO, RewardFlow and OPD algorithm/data contracts; backend and runtime support depend on the route. |
| Choice of improvement actions | Fixed compositions, skill-guided agent optimization, bounded adaptive/numeric workflows and Self-HPO phase composition. |
| Solutions under a fixed harness | Naive Pi-only or Apollo+Pi: solution programs evolve while the harness stays fixed. |

Not every algorithm has a generic unified CLI route. ComBEE is an explicit GEPA
reflection strategy; a method name does not establish upstream parity or
scientific gains. Supported artifacts, parameters, native dependencies and
continuation behavior are described in the [method reference](docs/reference/methods.md).

## Install

**Public dependency qualification is pending.** A verified public Alpha package
combination is not yet available. Installation requires supplied, independently
verified wheels and a complete hash-locked requirements file for the selected
platform/profile; package names and version ranges alone do not qualify a build.

```bash
python3 -m venv .venv
. .venv/bin/activate
: "${ALPHA_WHEELHOUSE:?Set the verified wheelhouse}"
: "${ALPHA_REQUIREMENTS:?Set the complete hash-locked requirements file}"
python -m pip install --no-index --find-links "$ALPHA_WHEELHOUSE" \
  --require-hashes -r "$ALPHA_REQUIREMENTS"
python -m pip check
```

The base artifact/history API needs Core and Hebe. CLI operations additionally
need a compatible Core CLI resolving `alphahebe.api`. Diana routes require the
exact reviewed pin and trust anchor; Apollo tools use a separate measured
interpreter and admitted sandbox. Training also requires its selected engine,
data/checkpoint and device profile.

[Installation profiles](docs/guides/installation.md) ·
[Compatibility](docs/reference/compatibility.md) ·
[Validation scope](docs/reference/validation.md)

## Quick start

The matching source tree or source distribution supplies the launchers. Each
`run_<method>.sh` contains its experiment parameters and recipe: an external
`--config` file is not required. Help needs no model or task assets:

```bash
bash examples/ale_bench/run_gepa.sh --help
```

With the installed providers, pinned Pi executable, task dependencies and model
endpoint prepared, configuration validation checks the selected recipe without
calling a model or evaluator:

```bash
PYTHON=/absolute/env/bin/python PI_BIN=/absolute/path/to/pi \
  bash examples/ale_bench/run_gepa.sh validate
```

The same script starts the experiment with its embedded settings:

```bash
bash examples/ale_bench/run_gepa.sh

SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh
```

`examples/` contains 21 scripts. ALE-Bench provides GEPA, Meta-Harness and naive;
each of `circle_packing`, `third_autocorr_ineq` and `sums_diffs_finite_sets` also
provides TextGrad, SkillOpt and AFlow. The scripts expose deployment and limit
variables plus `--set` overrides. Their supplied settings are standalone recipes,
not reproductions of the retired matched protocols.

Every task has `run_naive.sh`. Its default is fixed Pi-only; the explicitly
selected Apollo+Pi mode additionally requires the measured provider environment
and tool sandbox. Naive uses a fresh output directory and has no resume; generic
optimization continuation remains method-specific.

[Commands and shell parameters](docs/guides/quickstart.md) ·
[Benchmark assets and scoring](docs/guides/benchmarks.md)

## Repository layout

```text
.
├── alphahebe/        Optimization package, API and runtime resources
├── examples/         Self-contained shell recipes grouped by task
├── scripts/          Unified baseline runner and upstream task catalog
├── tests/            Source unit, contract and integration checks
├── docs/             Current manual and separately controlled private records
├── third_party/      Third-party licenses and attribution
└── pyproject.toml    Distribution and optional dependency profiles
```

### Inside `alphahebe/`

```text
alphahebe/
├── api.py            Lazy versioned application interface
├── artifacts/        Immutable material, codecs and lineage
├── optimization/
│   ├── lifecycle/    Feedback, budgets, proposal, evaluation and selection
│   ├── evidence/     Admitted evidence and projections
│   ├── methods/      Agent, text/source and model implementations
│   └── skills/       Runtime instruction resources
├── workflows/        Fixed, adaptive, numeric and baseline compositions
├── runs/             Durable versions, jobs, receipts and history
├── backends/         Selected training engines and checkpoint handling
├── integrations/     Explicit provider, harness and artifact adapters
└── _internal/        Shared private primitives
```

[Package map](alphahebe/README.md) · [Ownership](docs/architecture/ownership.md) ·
[Public operations](docs/reference/public-api.md)

## Develop and validate

Development uses the matching full source checkout and selected provider/dependency
profile. Unit/contract tests, installed-artifact checks and native execution
qualify different boundaries. Child interpreters must resolve the same candidate
and admitted providers as their parent.

```bash
python -m pip install --no-deps -e .
python -m pytest tests -q -ra
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
```

Run history connects artifact identities, proposals, measurements, costs and
selection decisions. Supported continuation reconciles durable receipts and the
saved implementation/settings/budgets before dispatch. Old runs retain their
original environments; directory changes do not migrate historical checkpoints.

[Development workflow](docs/development/README.md) ·
[Test profiles](tests/README.md) ·
[History and recovery](docs/guides/history-and-recovery.md) ·
[Release notes](docs/release-notes.md)

[Apache 2.0 license](LICENSE) · [Third-party notices](third_party/NOTICE.txt)
