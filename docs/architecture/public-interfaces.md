# AlphaHebe cross-repository interfaces

Hebe owns artifact and checkpoint selection, training methods, promotion and
lineage. It calls the provider only for the selected operation. The
[ownership map](ownership.md) identifies the implementation owners.

| Provider → consumer | Public entry | Compatibility and details |
| --- | --- | --- |
| AlphaCore → Hebe | `alphacore.identity.measure_package`, `alphacore.json_codec.canonical_json_bytes`, `alphacore.storage.FileLease`, `alphacore.execution.owned_process.run_process_group` | Hebe declares the Core 0.1 dependency range. Installed content identity also binds execution and replay. See [package provenance](../development/package-provenance.md). |
| Hebe → AlphaCore CLI | `alphahebe.improvement_service.api` | `IMPROVEMENT_SERVICE_API_VERSION == 1`. The Core CLI owns commands and loads the exact Hebe operation on demand. See the [operation catalog](../guides/improvement-service.md). |
| AlphaDiana → Hebe | `alphadiana.workflows.config.experiment_config.ExperimentConfig` and `alphadiana.workflows.runner.Runner` | Verified execution requires the exact package contents in Hebe's trusted anchor. The [provider guide](../guides/integration.md) documents workload, evidence, and replay. |
| AlphaApollo → Hebe | `alphaapollo.native_runtime` | API version 1. Apollo opens and closes episodes. Hebe owns grouping, trajectory admission, training and checkpoint updates. See the [training consumer](../../alphahebe/integrations/apollo/README.md). |
| AlphaApollo → Hebe's matched Pi experiment | `alphaapollo.reasoning.agents.external.bridge.mcp_server` via `python -I -m` | Explicit Apollo interpreter and measured wheel digest. The [matched example](../../examples/text_opt_methods/harness_optimization/README.md) records the tool list, budget and completion receipt for that profile. |

## Evaluate a configuration version

Install the [verified Diana profile](../guides/native-diana-evaluator.md) and
use an authorized model endpoint. This example sends one task to a local
OpenAI-compatible endpoint. Replace the model and URL with that endpoint's
deployment identity.

```python
from alphahebe.integrations.diana.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.execution import DianaExecutor, EvaluationEnvelope

envelope = EvaluationEnvelope(
    {
        "benchmark_name": "custom",
        "scorer_name": "exact_match",
        "benchmark_config": {
            "problems": [{"id": "sum", "problem": "Compute 2 + 3.", "answer": "5"}]
        },
        "num_samples": 1,
        "task_retries": 0,
    }
)
candidate = DianaAgentConfigCodec().dump(
    {
        "name": "direct_llm",
        "version": "local-model-v1",
        "config": {"model": "local-model", "api_base": "http://127.0.0.1:8000/v1"},
    }
)
evidence = DianaExecutor("./private-evaluations", envelope).execute(candidate, candidate_id="seed")
```

The envelope is evaluator-owned and immutable. The candidate declares agent
name, version and agent configuration using `alphadiana.agent-config.v1`.
Diana scores the frozen task list, and Hebe checks task/sample identity and
cardinality before projecting `ExecutionEvidence`. Complete evidence includes
score, per-sample rewards and successes, cost, evaluator digest and opaque
references. Missing credentials and unsupported provenance fail at admission.
Worker failure or timeout yields failed evidence with a private execution
reference. Use separate search and protected promotion envelopes.

Diana writes the raw evaluator records below the caller's private execution
root. Hebe's `RunRepository` retains candidate versions and lineage, frozen
execution identity and public evidence references. Inspect or export retained
records with the [improvement service](../guides/improvement-service.md).
Replaying an execution requires the original evaluator envelope, a compatible
verified provider and the retained candidate. A new provider pin creates a
new execution binding. Existing JSON histories remain readable.

`export_artifact(repository, version_id, destination)` publishes the complete
portable artifact directory with an exclusive same-filesystem rename. Existing
files, directories, and final symlinks are preserved and cause `FileExistsError`,
including when another writer creates the destination during staging.
The destination filesystem must support the macOS `RENAME_EXCL` or Linux
`RENAME_NOREPLACE` rename. Other configurations fail with `ENOTSUP` and remove
the incomplete staging directory. If the final parent sync fails after
publication, the complete export can already be visible. Inspect it before
retrying. See [Core's storage boundary](https://example.invalid/private-reference)
for the shared file-publication and durability conventions.
