<h1 align="center">
  <img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="160"><br>
  AlphaHebe
</h1>

**Bounded improvement of agent harnesses and model checkpoints using task feedback.**

AlphaHebe proposes and evaluates candidate changes, retains their evidence and
records which version was selected. Its optimization targets include prompts,
skills, workflows, source artifacts and model weights. Fixed recipes and bounded
agent-driven workflows share versioned artifacts, budgets and durable history.
The outcome can be an improved candidate or a decision to retain the baseline.

[Installation](#install) · [Quick start](#quick-start) · [Methods](#method-families) · [Results](#preliminary-optimization-results) · [Documentation](docs/README.md) · [Public API](docs/reference/public-api.md)

[Lifecycle](#improvement-lifecycle) · [Workflows](#how-it-fits-together) · [Repository layout](#repository-layout) · [Development](docs/development/README.md)

## Improvement lifecycle

Model/agent inference is **Run**, outside Hebe's four improvement stages.
Hebe consumes the admitted task feedback, proposes changes, measures candidates
and selects a version. The selected harness or checkpoint returns to Run.

![Model/agent Run produces trajectories and feedback. Hebe owns 1 Diagnose, 2 Propose, 3 Evaluate and 4 Select. The selected version returns to Run; history is saved throughout.](docs/assets/improvement-lifecycle.svg)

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

## Preliminary optimization results

Snapshot: **27 November 2026, 22:47 Hong Kong time**. These tables use completed
runs from one retry-enabled batch: **36/54 Pi-only** and **31/54 Apollo + Pi** runs.
Ongoing runs and earlier batches are excluded; update this snapshot as more runs finish.

Each cell is the **mean of the best valid score from each completed seed**;
`(n/3)` counts completed seeds out of seeds 0, 1 and 2. `—` means none completed.
All included runs consumed their 18 logical solve slots and their selected
programs passed a final same-task rejudge. Scores below are from search;
final rejudge scores are recorded separately. Partial cells may use different
seed sets and are not final rankings.

Both settings use Qwen3.8-27B-FP8, Pi 1.5.0 and the original judges at
SkyDiscover revision `700711ec4c37d0be677456f66d38461310c0bcf8`.
The fixed harness evolves one solution over 18 consecutive rounds. Hebe measures
the initial harness and up to five proposed harnesses, with three consecutive
solution rounds per harness, restarting each harness from the same seed program.
Each solver attempt allows 16 tool calls and 18 assistant turns, with no
whole-solve wall-clock deadline. Solver and proposer each allow up to 10 extra
attempts for invalid or missing output. Equal logical solve budgets do not imply
equal total model calls, tokens or runtime.

### Pi-only

Pi uses its native tools. The first row keeps the harness fixed; the other rows
use Hebe to optimize it.

| Method | Circle Packing: radius sum ↑ | Third autocorrelation: C₃ ↓ | Sums/differences of finite sets: C₆ ↑ |
| --- | ---: | ---: | ---: |
| Fixed harness | 2.62033 (3/3) | 1.52185 (3/3) | 1.10995 (1/3) |
| GEPA | 2.58650 (2/3) | 1.49505 (3/3) | 1.11423 (2/3) |
| Meta-Harness | 2.60980 (3/3) | 1.48057 (3/3) | — |
| AFlow | 2.58577 (2/3) | 1.46965 (3/3) | — |
| SkillOpt | 2.60930 (2/3) | 1.46456 (3/3) | 1.12128 (1/3) |
| TextGrad | 2.57972 (2/3) | 1.48919 (3/3) | — |

### Apollo + Pi

Pi receives AlphaApollo tools. The fixed control and all Hebe methods use this
same tool setting.

| Method | Circle Packing: radius sum ↑ | Third autocorrelation: C₃ ↓ | Sums/differences of finite sets: C₆ ↑ |
| --- | ---: | ---: | ---: |
| Fixed harness | 2.59612 (2/3) | 1.49774 (3/3) | — |
| GEPA | 2.59087 (3/3) | 1.47290 (3/3) | — |
| Meta-Harness | 2.60743 (3/3) | 1.47785 (2/3) | — |
| AFlow | 2.59839 (2/3) | 1.47920 (3/3) | — |
| SkillOpt | 2.57831 (3/3) | 1.46482 (3/3) | 1.11596 (1/3) |
| TextGrad | 2.61584 (1/3) | 1.47470 (2/3) | — |

C₃ is complete for every Pi-only method. Among methods with all three seeds
complete, SkillOpt has the lowest mean C₃ in both settings: 3.76% lower than
fixed Pi and 2.20% lower than fixed Apollo + Pi. These are descriptive
three-seed results, not claims of statistical significance or a new best single-run score.

For partial cells, two completed seeds are 0 and 1, except Apollo + Pi TextGrad
on C₃ (0 and 2). Single-seed cells use seed 0 for Pi-only C₆, seed 2 for
Apollo + Pi TextGrad on Circle Packing, and seed 1 for Apollo + Pi SkillOpt on C₆.
Apollo + Pi GEPA on C₃ includes one exhausted, unscored solver slot at seed 0
and a parent-harness fallback after proposer exhaustion at seed 2. Those slots
consume their logical budgets; fresh solves under the fallback parent are
counted, and no score is invented for the unscored slot.

[Task definitions and scoring](docs/guides/benchmarks.md)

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
export PYTHON=/absolute/env/bin/python
export PI_BIN=/absolute/path/to/pi
bash examples/ale_bench/run_gepa.sh validate
```

In the same shell, start the experiment with the same environment and embedded settings:

```bash
bash examples/ale_bench/run_gepa.sh

SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh
```

`examples/` contains 21 scripts. ALE-Bench provides GEPA, Meta-Harness and naive;
each of `circle_packing`, `third_autocorr_ineq` and `sums_diffs_finite_sets` also
provides TextGrad, SkillOpt and AFlow. The scripts expose deployment and limit
variables plus `--set` overrides. Record the resolved settings and provider
identities for reproducible comparisons.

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
├── docs/             User manual, API reference and contributor guides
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
saved implementation/settings/budgets before dispatch. Continuation requires the
run's recorded environment and implementation identity.

[Development workflow](docs/development/README.md) ·
[Test profiles](tests/README.md) ·
[History and recovery](docs/guides/history-and-recovery.md) ·
[Release notes](docs/release-notes.md)

[Apache 2.0 license](LICENSE) · [Third-party notices](third_party/NOTICE.txt)
