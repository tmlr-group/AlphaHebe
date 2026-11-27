# Diana integration

These modules connect Hebe artifacts and optimization workflows to the pinned
Diana evaluator. Select an adapter through the entry points below.

The package root holds its entry point and trusted provider resources. Python
implementations are grouped by their responsibility.

| Directory | Responsibility |
| --- | --- |
| `runtime/` | Evaluation, isolated execution, provenance and replay |
| `harnesses/` | Source, prompt and Pi harness adapters |
| `optimization/` | Optimizer composition, feedback and diagnosis |
| `models/` | Checkpoint evaluation and native model harnesses |
| `training/` | Captured trajectory and token-batch adapters |
| `serving/` | Model endpoints, token capture and vLLM compatibility |
| `benchmarks/` | ALE and EvoX protocol adapters |
| `_internal/` | Shared private setup and admission helpers |

| Task | Entry points |
| --- | --- |
| Execute an evaluation or replay saved evidence | [execution.py](runtime/execution.py), [worker.py](runtime/worker.py), [replay.py](runtime/replay.py) |
| Verify the evaluator and installed plugins | [provenance.py](runtime/provenance.py), [pin.json](pin.json), [provenance-anchor.json](provenance-anchor.json) |
| Submit a retained program | [source_submission.py](harnesses/source_submission.py) |
| Bind ALE submissions and read public revision feedback | [benchmarks/ale_bench.py](benchmarks/ale_bench.py) |
| Resolve EvoX catalog assets and project optimizer feedback | [benchmarks/evox.py](benchmarks/evox.py) |
| Optimize a prompt, Pi extension or harness source | [optimize.py](optimization/optimize.py), [prompt_workflow.py](optimization/prompt_workflow.py), [pi_workflow.py](harnesses/pi_workflow.py), [harness_source.py](harnesses/harness_source.py) |
| Execute source-based harnesses | [source.py](harnesses/source.py), [process_harness.py](harnesses/process_harness.py), [container_source.py](harnesses/container_source.py) |
| Evaluate a checkpoint or select its native harness | [model_evaluation.py](models/evaluation.py), [model_config.py](models/config.py), [model_harness.py](models/harness.py) |
| Serve a checkpoint or capture its token stream | [serving/vllm_server.py](serving/vllm_server.py), [serving/policy_server.py](serving/policy_server.py), [serving/token_capture.py](serving/token_capture.py) |
| Select a supported vLLM precision or route-capture profile | [serving/fp32_gdn.py](serving/fp32_gdn.py), [serving/fp32_lora.py](serving/fp32_lora.py), [serving/gdn_precision.py](serving/gdn_precision.py), [serving/route_capture.py](serving/route_capture.py) |
| Collect training input from Diana | [capture.py](training/capture.py), [sampling.py](training/batch_sampling.py), [training/](training/) |
| Diagnose public search feedback | [diagnosis.py](optimization/diagnosis.py), [search_feedback.py](optimization/search_feedback.py) |

The [ALE and SkyDiscover examples](../../../examples/text_opt_methods/harness_optimization/)
own their task lists, experiment budgets, recipes and campaign recovery.
The baseline CLI uses the [experiment task catalog](../../experiments/skydiscover_tasks.py).
Diana owns benchmark definitions and scoring. Hebe consumes the resulting
evidence to select candidates and prepare training input. The
[verl collector](../../backends/verl/diana_collector.py) assembles training batches.

Private preparation and capture helpers live in [_internal/](_internal/).
In particular, [harness_preflight.py](_internal/harness_preflight.py) checks
candidate effects before evaluation, and [native_config.py](_internal/native_config.py)
validates serving settings shared with the training backend.

Python module paths participate in execution identity. Continue saved runs
with the Hebe revision and environment recorded by those runs.
