# Integration directory

Start with the provider or boundary you need. The modules below connect Hebe's
optimization and training workflows to their selected runtime, evaluator, or
artifact format.

| What you need | Where to start |
| --- | --- |
| Find a Diana adapter by responsibility | [Diana directory index](diana/README.md) |
| Submit an evaluation, read its evidence, or replay it | [Diana execution](diana/runtime/execution.py), [worker](diana/runtime/worker.py), [replay](diana/runtime/replay.py), and [provider verification](diana/runtime/provenance.py) |
| Check whether a candidate changes a harness request | [Harness source adapter](diana/harnesses/harness_source.py) and its internal [preflight](diana/_internal/harness_preflight.py) and [extension helpers](diana/_internal/harness_hooks.py) |
| Submit retained source or adapt benchmark feedback | [Source submission](diana/harnesses/source_submission.py), [ALE-Bench](diana/benchmarks/ale_bench.py), and [EvoX](diana/benchmarks/evox.py) |
| Serve a checkpoint or capture native tokens | [Diana serving adapters](diana/serving/) |
| Find the matched ALE-Bench or SkyDiscover workflow | [ALE-Bench example](../../examples/text_opt_methods/harness_optimization/ale/) and [SkyDiscover example](../../examples/text_opt_methods/harness_optimization/skydiscover/). The [matched recipes](../../examples/text_opt_methods/harness_optimization/README.md) describe the Pi and optional Apollo tool profiles. |
| Capture scored trajectories for model training | [Diana capture](diana/training/capture.py) and [sampling](diana/training/batch_sampling.py). The [verl collector](../backends/verl/diana_collector.py) assembles the resulting training batches. |
| Generate and apply an optimizer proposal through Pi | [Pi SDK bridge](pi/README.md), [proposer](pi/proposer.py), [session and resume](pi/session.py), and [campaign runtime](improver_pi/local.py). The [versioned API references](api_docs/) are proposal inputs. |
| Call a different model or diagnosis provider | [OpenAI-compatible transport](openai.py), [Codex proposer](codex.py), [bounded local chat](bounded_chat.py), or [AdaMAST diagnosis](adamast/backend.py) |
| Bind an artifact to a workflow | [Configuration](configuration_search.py), [source](source_search.py), [classification](classification_search.py), and [Hugging Face checkpoints](huggingface.py) |

The [ownership map](../../docs/architecture/ownership.md) describes the handoff
between providers, Hebe workflows, and training backends. Diana owns benchmark
execution and scoring. Hebe uses the returned evidence to select candidates or
prepare training input.

The baseline CLI lists and selects SkyDiscover tasks through the
[experiment task catalog](../experiments/skydiscover_tasks.py).

## Source examples

The [improver demo](../../examples/workflows/improver_agent_live.py) keeps its
Codex loopback, Podman runner, and extension template beside its entry point.
The [source-service demo](../../examples/integrations/service_source_smoke.py)
keeps its host-service and Linux namespace helpers beside its entry point.
Both sets of helpers live with the repository's source examples. See the
[example catalog](../../examples/README.md) for execution requirements.
