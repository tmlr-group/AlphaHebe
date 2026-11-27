# Versioned application API

Frontends load `alphahebe.api`, whose `IMPROVEMENT_SERVICE_API_VERSION` is 1.
Operations resolve lazily to existing owners, preserving their signatures and
exceptions. Importing the port does not start a provider or allocate a trainer.
Do not load the retired `alphahebe.improvement_service.api` path.

| Operation family | Exported names |
| --- | --- |
| History | `RunRepository`, `RunHistory`, `inspect_run` |
| Artifact operations | `export_artifact`, `materialize_version`, `restore_version`, `fork_version` |
| Fixed/numeric composition | `load_pipeline_config`, `run_pipeline`, `NumericJobs`, `NumericImprovementJobs`, `run_numeric_campaign` |
| Diana optimization/replay | `optimize_diana_file`, `replay_diana_execution`, `DianaEvaluationEnvelope`, `DianaModelEvaluator` |
| Training | `run_off_policy`, `run_hf_training`, `run_apple_metal_sft`, `run_pretraining`, `prepare_reference_cache` |
| Conversion/parity | `get_checkpoint_converter`, `decoder_weights_parity`, `causal_mlp_logit_parity` |
| Packaged recipe lookup | `training_config_resource` for `off_policy` and `hf` |

Use the [history guide](../guides/history-and-recovery.md),
[integrations](../guides/integration.md) and [model learning](../guides/model_learning.md)
for admission requirements. A callable's presence does not mean its optional
native dependencies are installed. The operation's owning module is authoritative
for parameters and validation; the API adds no duplicate job/history state.

Provider-neutral contracts include `ArtifactPayload`/`ArtifactVersion`, lifecycle
evaluation/selection contracts and native training batch types. They do not grant
permission to execute external tasks or expose protected data.

Package resources used at runtime include backend YAML recipes, runtime skill
text/evaluations, Pi bridge assets, Diana pin/anchor and Pi/OpenCode API documents.
Preserve their bytes and identities independently of prose documentation cleanup.
