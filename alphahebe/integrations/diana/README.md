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
| Execute an evaluation or replay saved evidence | [runtime/execution.py](runtime/execution.py), [runtime/worker.py](runtime/worker.py), [runtime/replay.py](runtime/replay.py) |
| Verify the evaluator and installed plugins | [runtime/provenance.py](runtime/provenance.py), [selected approval](approval-20261129-b3872286.json) |
| Submit a retained program | [harnesses/source_submission.py](harnesses/source_submission.py) |
| Bind ALE submissions and read public revision feedback | [benchmarks/ale_bench.py](benchmarks/ale_bench.py) |
| Resolve EvoX catalog assets and project optimizer feedback | [benchmarks/evox.py](benchmarks/evox.py) |
| Optimize a prompt, Pi extension or harness source | [optimization/optimize.py](optimization/optimize.py), [optimization/prompt_workflow.py](optimization/prompt_workflow.py), [harnesses/pi_workflow.py](harnesses/pi_workflow.py), [harnesses/harness_source.py](harnesses/harness_source.py) |
| Execute source-based harnesses | [harnesses/source.py](harnesses/source.py), [harnesses/process_harness.py](harnesses/process_harness.py), [harnesses/container_source.py](harnesses/container_source.py) |
| Evaluate a checkpoint or select its native harness | [models/evaluation.py](models/evaluation.py), [models/config.py](models/config.py), [models/harness.py](models/harness.py) |
| Serve a checkpoint or capture its token stream | [serving/vllm_server.py](serving/vllm_server.py), [serving/policy_server.py](serving/policy_server.py), [serving/token_capture.py](serving/token_capture.py) |
| Select a supported vLLM precision or route-capture profile | [serving/fp32_gdn.py](serving/fp32_gdn.py), [serving/fp32_lora.py](serving/fp32_lora.py), [serving/gdn_precision.py](serving/gdn_precision.py), [serving/route_capture.py](serving/route_capture.py) |
| Collect training input from Diana | [training/capture.py](training/capture.py), [training/batch_sampling.py](training/batch_sampling.py), [training/](training/) |
| Project scored examples without benchmark rules | [optimization/search_feedback.py](optimization/search_feedback.py) (`ScoredTrainingFeedback`) |
| Diagnose public search feedback | [optimization/diagnosis.py](optimization/diagnosis.py), [optimization/search_feedback.py](optimization/search_feedback.py) |

The selected approval contains the reviewed pin and source/wheel file maps.
Historical [pin](pin.json) and [anchor](provenance-anchor.json) records remain
unchanged and are not fallback providers for the current runtime. A new approval
is a new execution identity; use the recorded original environment to continue
old executions.

The [text optimization examples](../../../examples/) contain method shell launchers.
Shell recipes embed budgets and scoring; environment variables select deployment.
The baseline CLI resolves upstream task assets with its
[SkyDiscover catalog](../../../scripts/skydiscover_catalog.py).
Diana owns benchmark definitions and scoring. Hebe consumes the resulting
evidence to select candidates and prepare training input. The
[verl collector](../../backends/verl/rollouts/diana_collector.py) assembles training batches.

Private preparation and capture helpers live in [_internal/](_internal/).
In particular, [harness_preflight.py](_internal/harness_preflight.py) checks
candidate effects before evaluation, and [native_config.py](_internal/native_config.py)
validates serving settings shared with the training backend.

Python module paths participate in execution identity. Continue saved runs
with the Hebe revision and environment recorded by those runs.


`ScoredTrainingFeedback` projects explicitly selected numeric metrics and authorized
candidate verdicts for any bound scorer. Pi target feedback uses this shared
projection, without EvoX scorer restrictions or circle-packing fields.
`EvoXTrainingFeedback` is an opt-in benchmark adapter that additionally validates
public geometry through Diana. Its existing output contract is retained.
The Pi target projection identities are version 2; earlier feedback stays with
its recorded implementation and environment.

Command parsing belongs to Core CLI. Call its improvement and replay commands;
Hebe exposes the backend operations through `alphahebe.api`.

The current approval selects Diana at `b38722863f2f8d889eb0f62e225716b331ed2f89`.
Benchmark plugins use its canonical ALE, HLE, SkyDiscover and Harbor modules;
benchmark/scorer names and registry identity checks are unchanged. The preceding
[20261128 approval](approval-20261128.json) and the superseded
[11b8 candidate](approval-20261129-11b8b4d2.json),
[5aee candidate](approval-20261129-5aee6956.json) and
[d0c6 candidate](approval-20261129-d0c6a5e2.json) remain immutable historical
records, not alternative providers for this runtime. The 11b8 candidate passed
its source tests but was superseded before formal combination qualification.
The 5aee provider and its selecting Hebe implementation passed their source
tests and scoped local model checks; that combination was superseded without
formal approval after a separate CLI cancellation failure. Historical records
remain readable, but no preceding provider is a runtime fallback.
The d0c6 provider and its selecting Hebe implementation passed their source
tests and scoped local model checks. That combination was superseded by new
upstream runtime changes before formal approval.
