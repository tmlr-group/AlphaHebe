# Integration directory

Integrations adapt an external provider or a versioned artifact to Hebe's
existing contracts. Task rules and experiment settings belong to examples.

| Boundary | Start here |
| --- | --- |
| Evaluator, native capture, checkpoint harness or serving runtime | [Diana directory index](diana/README.md) |
| Already completed Apollo native trajectories to Hebe training samples | [Apollo adapter](apollo/README.md) |
| Optimizer reflection/proposal transport | [providers/openai.py](providers/openai.py), [Codex](providers/codex.py), [bounded local chat](providers/bounded_chat.py), [structured chat](providers/structured_chat.py) |
| Artifact materialization and feedback | [bindings/](bindings/): [configuration](bindings/configuration_search.py), [source](bindings/source_search.py), [classification](bindings/classification_search.py), [prompt workflow](bindings/prompt_workflow.py), [checkpoint format](bindings/huggingface.py) |
| Pinned Pi SDK and target identity | [Pi bridge](pi/README.md), [proposer](pi/proposer.py), [session and resume](pi/session.py), [target identity](pi/target_identity.py) |
| Multi-turn improvement transport | [improver/pi.py](improver/pi.py) and [local adapter](improver/local.py) |
| Optional evidence-backed diagnosis provider | [AdaMAST](adamast/backend.py) |
| Exact versioned proposal API resources | [api_docs/](api_docs/), loaded through [providers/api_references.py](providers/api_references.py) |
| Private request and process-isolation helpers | [_internal/](_internal/) |

Diana owns benchmark execution and scoring. Hebe uses its returned evidence for
candidate selection and training input. The [verl collector](../backends/verl/rollouts/diana_collector.py)
assembles validated token batches; training execution belongs to
[backends](../backends/README.md). Self-HPO's Diana sampling port is in
[diana/training/self_hpo.py](diana/training/self_hpo.py).

The [ALE-Bench](../../examples/text_opt_methods/harness_optimization/ale/) and
[SkyDiscover](../../examples/text_opt_methods/harness_optimization/skydiscover/)
examples own matched experiment rules and task catalogs. Their
[recipe index](../../examples/text_opt_methods/harness_optimization/README.md)
describes the optional Apollo tool profile. The baseline CLI's SkyDiscover catalog
is [an example-owned adapter](../../examples/text_opt_methods/harness_optimization/skydiscover/tasks.py).

The [improver](../../examples/workflows/improver_agent_live.py) and
[source-service](../../examples/integrations/service_source_smoke.py)
demonstrations keep their disposable runtime helpers beside their entry points.
See [examples](../../examples/README.md) and the
[ownership map](../../docs/architecture/ownership.md) for their execution scope.
