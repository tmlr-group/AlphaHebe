# Text optimization experiments

Each public directory names an experimental task and keeps its entrypoints, inputs and method recipes together. This follows verl-agent's task-named `run_<task>.sh` entries inside its trainer examples; Hebe places the task first and provides `run_<method>.sh` within it.

| Task | Contents |
| --- | --- |
| [ale_bench](ale_bench/) | Matched ALE-Bench Lite harness comparison (#142), recipes, public feedback and private audit protocol |
| [ahc027](ahc027/) | AHC027 evolving solver/harness experiment |
| [circle_packing](circle_packing/) | Circle packing with five text optimization methods and the native Pi client |
| [third_autocorr_ineq](third_autocorr_ineq/) | Autocorrelation inequality C3 with five methods |
| [sums_diffs_finite_sets](sums_diffs_finite_sets/) | Sum-difference finite sets C6 with five methods |
| [integer_reasoning](integer_reasoning/) | Diagnosis-assisted GEPA on constructed reasoning task families |
| [gsm8k](gsm8k/) | Bounded GEPA/Meta-Harness optimization on pinned GSM8K rows |
| [arithmetic](arithmetic/) | Small public arithmetic inputs and prompt-search configuration |
| [harness_marker](harness_marker/) | Constructed native Pi harness-editing integration exercise |

[`_shared/`](_shared/) contains code and seed resources used by these text experiments, including the SkyDiscover matched runner (#151). It is not a separate task. Model training examples, generic workflow walkthroughs and standalone validation tools have been removed. Constructed inputs needed by regression tests live under `tests/fixtures/`, outside the source distribution.

Install the selected provider profile before running. Native examples require caller-selected endpoints, credentials, immutable runtime images and upstream assets; no experiment is started by this index. Preserve historical receipts and use their original code/environment for continuation. Algorithms, scoring, task populations and budgets are unchanged by this source reorganization.

Reference layout: [verl-agent examples/grpo_trainer](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8/examples/grpo_trainer).
