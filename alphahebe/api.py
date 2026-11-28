"""Versioned in-process improvement operations over existing owners.

Importing this port does not load a trainer, model provider, Diana or Apollo.
Selecting an optional operation imports its owner and preserves its exact
callable, signature and exceptions. The port owns no job or history state.
"""

from importlib import import_module

IMPROVEMENT_SERVICE_API_VERSION = 1

_OPERATIONS = {
    "VerlTrainingBackend": ("alphahebe.backends.verl.runtime.jobs", "VerlTrainingBackend"),
    "DistributedTraining": (
        "alphahebe.backends.verl.runtime.distributed",
        "DistributedTraining",
    ),
    "run_off_policy": ("alphahebe.backends.verl.offline.off_policy", "main_entry"),
    "run_hf_training": ("alphahebe.backends.verl.on_policy.hf_training", "run_hf_training"),
    "run_apple_metal_sft": ("alphahebe.backends.huggingface.sft", "run_request"),
    "run_pretraining": ("alphahebe.backends.megatron.main_pretrain", "main_entry"),
    "prepare_reference_cache": (
        "alphahebe.backends.verl.offline.prepare_dpo_reference",
        "prepare_reference_cache",
    ),
    "get_checkpoint_converter": ("alphahebe.backends.megatron.converters", "get_converter"),
    "decoder_weights_parity": (
        "alphahebe.backends.megatron.converters.parity_check",
        "decoder_weights_parity",
    ),
    "causal_mlp_logit_parity": (
        "alphahebe.backends.megatron.converters.parity_check",
        "causal_mlp_logit_parity",
    ),
    "load_pipeline_config": ("alphahebe.workflows.fixed.config", "load_pipeline_config"),
    "run_pipeline": ("alphahebe.workflows.fixed.runtime", "run_pipeline"),
    "NumericJobs": ("alphahebe.workflows.numeric.jobs", "NumericJobs"),
    "NumericImprovementJobs": ("alphahebe.workflows.numeric.adaptive", "NumericImprovementJobs"),
    "run_numeric_campaign": ("alphahebe.workflows.numeric.campaign", "run_numeric_campaign"),
    "RunRepository": ("alphahebe.runs", "RunRepository"),
    "RunHistory": ("alphahebe.runs.history", "RunHistory"),
    "inspect_run": ("alphahebe.runs.operations", "inspect_run"),
    "export_artifact": ("alphahebe.runs.operations", "export_artifact"),
    "materialize_version": ("alphahebe.runs.restoration", "materialize_version"),
    "restore_version": ("alphahebe.runs.restoration", "restore_version"),
    "fork_version": ("alphahebe.runs.restoration", "fork_version"),
    "optimize_diana_file": ("alphahebe.integrations.diana.optimization.optimize", "run_file"),
    "replay_diana_execution": (
        "alphahebe.integrations.diana.runtime.replay",
        "replay_saved_execution",
    ),
    "DianaEvaluationEnvelope": (
        "alphahebe.integrations.diana.runtime.execution",
        "EvaluationEnvelope",
    ),
    "DianaModelEvaluator": (
        "alphahebe.integrations.diana.models.evaluation",
        "DianaModelEvaluator",
    ),
}
_CONFIG_RESOURCES = {
    "off_policy": "pkg://alphahebe.backends.verl.configs",
    "hf": "pkg://alphahebe.backends.verl.configs",
}


def training_config_resource(profile: str) -> str:
    """Return a stable Hydra package URI without importing a training engine.

    The caller retains its existing default recipe and compatibility aliases.
    This query does not validate native dependencies or authorize a job.
    """
    if profile not in _CONFIG_RESOURCES:
        raise ValueError(f"Unknown training profile: {profile!r}")
    return _CONFIG_RESOURCES[profile]


def __getattr__(name: str):
    if name not in _OPERATIONS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _OPERATIONS[name]
    return getattr(import_module(module), attribute)


def __dir__():
    return sorted(set(globals()) | set(_OPERATIONS))


__all__ = ["IMPROVEMENT_SERVICE_API_VERSION", "training_config_resource", *_OPERATIONS]
