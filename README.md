# <img src="docs/assets/alphahebe-logo.png" alt="" width="44" align="absmiddle"> AlphaHebe

AlphaHebe optimizes agent harnesses and models using task feedback.

[Features](#quick-feature-summary) · [Results](#results) · [Installation](#installation) · [Run examples](#run-examples) · [Docs](docs/README.md)

## Quick Feature Summary

| Category | Capabilities |
| --- | --- |
| Optimization targets | Prompts, skills, workflows, source code and model checkpoints |
| Harness methods | GEPA/ComBEE, TextGrad, SkillOpt, Meta-Harness and AFlow |
| Model methods | SFT, DPO, GRPO, CoDaPO, RewardFlow and OPD ([training profiles](docs/guides/model_learning.md)) |
| Search control | Budgeted proposals, candidate evaluation and selection |
| History | Versioned artifacts, scores and lineage; recovery on supported routes |
| Example tasks | ALE-Bench and three SkyDiscover mathematics tasks |

## Lifecycle

The model/agent runtime performs **Run**; Hebe handles steps **1–4**.

![Model/agent Run produces trajectories and feedback. Hebe diagnoses, proposes, evaluates and selects; the selected version returns to Run within budget, with run history retained throughout.](docs/assets/improvement-lifecycle.svg)

[Architecture](docs/architecture/ownership.md) · [Methods](docs/reference/methods.md) · [History and recovery](docs/guides/history-and-recovery.md)

## Results

Exploratory first pass completed on **2026-11-25**: `qwen3.8-27b-fp8`, RNG seed **0**, up to **18 solver slots per task/method**. Values are the selected source's raw objective, reproduced by the original verifier.

| Method | Circle packing ↑ | Autocorrelation C₃ ↓ | Finite sets C₆ ↑ |
| --- | ---: | ---: | ---: |
| Fixed Pi | 2.564211 | 1.523580 | 1.109543 |
| GEPA | 2.606147 | **1.469177** | 1.109949 |
| Meta-Harness | **2.609324** | 1.483052 | 1.111099 |
| TextGrad | 2.513901 | 1.496707 | 1.117309 |
| SkillOpt | 2.566488 | 1.480271 | **1.122326** |
| AFlow | 2.580040 | 1.478936 | 1.109801 |

These historical runs used the matched protocol. The standalone launchers below embed separate recipes. [Protocol, recorded costs and scope](docs/reference/validation.md#recorded-exploratory-results).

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
