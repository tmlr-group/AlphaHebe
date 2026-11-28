<p align="center">
  <img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="240">
</p>

<h1 align="center">AlphaHebe</h1>

<p align="center">
  <strong>Agent harness and model optimization from task feedback.</strong>
</p>

<p align="center">
  <a href="#quick-feature-summary">Features</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#run-examples">Run examples</a> ·
  <a href="docs/README.md">Documentation</a>
</p>

AlphaHebe diagnoses feedback, proposes harness edits or model updates, evaluates candidates and selects the next version within a defined budget. Run history preserves artifact versions, scores and lineage.

## Quick Feature Summary

| Category | Capabilities |
| --- | --- |
| Optimization targets | Prompts, skills, workflows, source code and model checkpoints |
| Harness methods | GEPA/ComBEE, TextGrad, SkillOpt, Meta-Harness and AFlow |
| Model methods | SFT, DPO, GRPO, CoDaPO, RewardFlow and OPD ([training profiles](docs/guides/model_learning.md)) |
| Distributed training | Multi-node SFT and GRPO through verl ([setup](docs/guides/verl-installation.md#multi-node-sft-and-grpo)) |
| Search control | Budgeted proposals, candidate evaluation and selection |
| History | Versioned artifacts, scores and lineage; recovery on supported routes |
| Example tasks | ALE-Bench and three SkyDiscover mathematics tasks |

## Lifecycle

The model/agent runtime performs **Run**; Hebe handles steps **1–4**.

![Model/agent Run produces trajectories and feedback. Hebe diagnoses, proposes, evaluates and selects; the selected version returns to Run within budget, with run history retained throughout.](docs/assets/improvement-lifecycle.svg)

[Architecture](docs/architecture/ownership.md) · [Methods](docs/reference/methods.md) · [History and recovery](docs/guides/history-and-recovery.md)

## Results

Reported scores include the verified initial solution at round 0; mean ± sample standard deviation is over all three runs.

| Method | Circle Packing ↑ | C₃ ↓ | C₆ ↑ |
| --- | ---: | ---: | ---: |
| Initial solution (round 0) | 0.959764 | 2.516832 | 1.004559 |
| Fixed Pi | 2.586599 ± 0.020237 | 1.486614 ± 0.032071 | 1.114154 ± 0.007985 |
| GEPA | 2.587547 ± 0.040195 | 1.474862 ± 0.011285 | 1.109678 ± 0.000234 |
| Meta-Harness | 2.600948 ± 0.034122 | 1.480848 ± 0.012800 | 1.110197 ± 0.000807 |
| AFlow | **2.608853 ± 0.026153** | 1.652726 ± 0.300748 | 1.078684 ± 0.064469 |
| SkillOpt | 2.605594 ± 0.034181 | **1.469186 ± 0.009868** | **1.116794 ± 0.006292** |
| TextGrad | 2.583528 ± 0.060700 | 1.654457 ± 0.299626 | 1.112915 ± 0.003982 |

![Pi-only optimization: full-search means and sample standard deviations above, means and sample standard deviations for rounds 12 to 18 below, with exact final means. Fixed Pi is highlighted; the C6 detail axis is 1.10 to 1.12.](docs/assets/pi-only-optimization-curves.png)

[Full-range curves, including the initial solution and AFlow on C₆](docs/assets/pi-only-optimization-curves-full-range.png)

### AlphaApollo + Pi RSI

![AlphaApollo runs the agent, AlphaDiana measures its performance, and AlphaHebe optimizes the harness or model. All three share AlphaCore.](docs/assets/agent-ecosystem.svg)

| Method | Circle Packing ↑ | C₃ ↓ | C₆ ↑ |
| --- | ---: | ---: | ---: |
| Fixed Apollo + Pi | 2.577889 ± 0.033125 | 1.497744 ± 0.057713 | 1.109678 ± 0.000234 |
| GEPA | 2.590870 ± 0.046141 | 1.472900 ± 0.009326 | 1.114829 ± 0.008933 |
| Meta-Harness | 2.607427 ± 0.017473 | 1.473075 ± 0.008375 | 1.109629 ± 0.000149 |
| AFlow | 2.600394 ± 0.029446 | 1.479199 ± 0.020698 | 1.109764 ± 0.000205 |
| SkillOpt | 2.578306 ± 0.038376 | 1.464818 ± 0.003469 | 1.112581 ± 0.003223 |
| TextGrad | 2.576881 ± 0.037332 | 1.517116 ± 0.074341 | 1.109543 ± 0.000000 |

## Installation

Installation uses Conda and a matching source checkout or sdist. Python must match the selected profile (**3.10+**, with **3.12** shown below). Public package qualification is pending; installation currently uses a supplied **verified wheelhouse and hash-locked profile**.

```bash
conda create -n alphahebe python=3.12 pip -y
conda activate alphahebe
python -m pip install --no-index --find-links "/path/to/verified/wheels" \
  --require-hashes -r "/path/to/profile.lock"
python -m pip check
```

[Installation profiles](docs/guides/installation.md) cover Core/Hebe, CLI, Diana and training dependencies. [Benchmark setup](docs/guides/benchmarks.md#task-assets-and-scoring) covers the pinned Pi runtime, task assets and native judge prerequisites.

## Run Examples

The commands run GEPA against an existing model endpoint. Deployment values are configured once; `SKYDISCOVER_ROOT` is used by the three mathematics tasks.

```bash
export MODEL="served-model-name"
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="endpoint-api-key"
export PI_BIN="/path/to/pinned/pi"
export SKYDISCOVER_ROOT="/path/to/pinned/skydiscover"
```

### ALE-Bench

```bash
ALE_TASK=ahc027 bash examples/ale_bench/run_gepa.sh
```

### Circle Packing

```bash
bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh
```

### Autocorrelation C₃

```bash
bash examples/skydiscover_math_optimization/third_autocorr_ineq/run_gepa.sh
```

### Finite Sets C₆

```bash
bash examples/skydiscover_math_optimization/sums_diffs_finite_sets/run_gepa.sh
```

Recipes are embedded in each script. `--help` lists options; `validate` compiles the configuration without model or evaluator dispatch. Each task also has `run_naive.sh` for a fixed Pi harness. [Other methods, parameters and resume](docs/guides/quickstart.md).

[API](docs/reference/public-api.md) · [Development](docs/development/README.md) · [Validation scope](docs/reference/validation.md) · [Release notes](docs/release-notes.md)

[Apache 2.0](LICENSE) · [Third-party notices](third_party/NOTICE.txt)
