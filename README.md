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

![Pi-only final best-so-far results: mean and sample standard deviation over seeds 0, 1 and 2, including the verified initial solution. Fixed Pi is gray and Hebe methods use green shades; axis breaks mark truncated y-axes.](docs/assets/pi-only-final-best-bars.png)

![Pi-only optimization: full-search means and sample standard deviations above, means and sample standard deviations for rounds 12 to 18 below, with exact final means. Fixed Pi is highlighted; the C6 detail axis is 1.10 to 1.12.](docs/assets/pi-only-optimization-curves.png)

[Full-range curves, including the initial solution and AFlow on C₆](docs/assets/pi-only-optimization-curves-full-range.png)

### AlphaApollo + Pi RSI

![AlphaApollo runs the agent, AlphaDiana measures its performance, and AlphaHebe optimizes the harness or model. All three share AlphaCore.](docs/assets/agent-ecosystem.svg)

![Apollo + Pi recorded best results: mean and sample standard deviation over three seeds from the 28 November 2026, 00:40 HKT snapshot, including unfinished runs. The fixed baseline is gray and Hebe methods use green shades; axis breaks mark truncated y-axes.](docs/assets/apollo-pi-best-bars.png)

## Installation

Installation uses Conda and a matching source checkout or sdist. First-party dependencies are pinned to exact release commits. Python **3.10+** is required; **3.12** is shown below. The commands require those commits to be available in the public repositories; this candidate has not yet been published there.

```bash
conda create -n alphahebe python=3.12 pip -y
conda activate alphahebe
python -m pip install ".[cli,diana,gepa]"
python -m pip check
```

[Installation profiles](docs/guides/installation.md) list the pinned commits and the candidate wheel route. Apollo trajectory access uses the optional `apollo` extra. [Benchmark setup](docs/guides/benchmarks.md#task-assets-and-scoring) covers the pinned Pi runtime, task assets and native judge prerequisites.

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

## Citation

If you use AlphaHebe in your research, please cite [AlphaApollo](https://arxiv.org/abs/2510.06261):

```bibtex
@article{zhou2025alphaapollo,
  title   = {{AlphaApollo}: A System for Deep Agentic Reasoning},
  author  = {Zhou, Zhanke and Cao, Chentao and Feng, Xiao and Li, Xuan and Li, Zongze and Lu, Xiangyu and Yao, Jiangchao and Huang, Weikai and Cheng, Tian and Zhang, Jianghangfan and Jiang, Tangyu and Xu, Linrui and Zheng, Yiming and Miranda, Brando and Liu, Tongliang and Koyejo, Sanmi and Sugiyama, Masashi and Han, Bo},
  journal = {arXiv preprint arXiv:2510.06261},
  year    = {2025}
}
```

[Apache 2.0](LICENSE) · [Third-party notices](third_party/NOTICE.txt)
