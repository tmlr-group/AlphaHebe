"""Compile the offline preference route to the existing verl DPO entry point."""

from __future__ import annotations

import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path

from alphahebe.workflows.baselines.unified import UnifiedSpecificationError

# Public baseline controls and their actual native DPO consumers. Batching uses
# preference pairs globally, but flattened chosen/rejected sequences per microbatch.
DPO_CONTROL_BINDINGS = {
    "total_steps": ("trainer.total_training_steps", 2),
    "total_epochs": ("trainer.total_epochs", 1),
    "micro_batch_size": ("data.micro_batch_size_per_gpu", 2),
    "train_batch_size": ("data.train_batch_size", 128),
    "learning_rate": ("optim.lr", 1e-6),
    "beta": ("alphahebe.dpo.beta", 0.1),
    "label_smoothing": ("alphahebe.dpo.label_smoothing", 0.0),
    "reference_free": ("alphahebe.dpo.reference_free", False),
    "device": ("trainer.device", "cuda"),
    "seed": ("trainer.seed", 23),
    "max_length": ("data.max_length", 2048),
    "truncation": ("data.truncation", "error"),
    "prompt_key": ("data.prompt_key", "prompt"),
    "chosen_key": ("data.chosen_key", "chosen"),
    "rejected_key": ("data.rejected_key", "rejected"),
    "sample_id_key": ("data.sample_id_key", "sample_id"),
    "apply_chat_template_kwargs": ("data.apply_chat_template_kwargs", {}),
    "num_workers": ("data.num_workers", 0),
    "save_freq": ("trainer.save_freq", -1),
    "max_checkpoints": ("trainer.max_ckpt_to_keep", None),
}


DPO_TRAINING_KEYS = frozenset(DPO_CONTROL_BINDINGS) | {
    "backend",
    "preference_data",
    "reference_cache",
    "reference_model",
    "reference_revision",
    "checkpoint",
}


def _dpo_controls(training):
    unknown = set(training) - DPO_TRAINING_KEYS
    if unknown:
        raise UnifiedSpecificationError(f"Unsupported offline DPO controls: {sorted(unknown)}")
    if training.get("backend", "verl") != "verl":
        raise UnifiedSpecificationError("Offline DPO uses the existing verl backend")
    values = deepcopy(
        {key: training.get(key, default) for key, (_, default) in DPO_CONTROL_BINDINGS.items()}
    )
    for key in (
        "total_steps",
        "total_epochs",
        "micro_batch_size",
        "train_batch_size",
        "max_length",
    ):
        if type(values[key]) is not int or values[key] <= 0:
            raise UnifiedSpecificationError(f"training.{key} must be a positive integer")
    for key in ("seed", "num_workers"):
        if type(values[key]) is not int or values[key] < 0:
            raise UnifiedSpecificationError(f"training.{key} must be a non-negative integer")
    if values["seed"] >= 2**32:
        raise UnifiedSpecificationError("training.seed must be smaller than 2**32")
    micro = values["micro_batch_size"]
    if micro % 2 or 2 * values["train_batch_size"] % micro:
        raise UnifiedSpecificationError(
            "DPO training.micro_batch_size counts flattened chosen/rejected sequences; "
            "it must be even and divide 2 * training.train_batch_size (preference pairs)"
        )
    for key in ("beta", "learning_rate"):
        value = values[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise UnifiedSpecificationError(f"training.{key} must be positive and finite")
    smoothing = values["label_smoothing"]
    if (
        isinstance(smoothing, bool)
        or not isinstance(smoothing, (int, float))
        or not math.isfinite(smoothing)
        or not 0 <= smoothing <= 0.5
    ):
        raise UnifiedSpecificationError("training.label_smoothing must be in [0, 0.5]")
    if type(values["reference_free"]) is not bool:
        raise UnifiedSpecificationError("training.reference_free must be a boolean")
    if values["device"] not in ("cpu", "cuda"):
        raise UnifiedSpecificationError("The verl DPO route supports device cpu or cuda, not Metal")
    if values["truncation"] not in ("error", "left", "right"):
        raise UnifiedSpecificationError("training.truncation must be error, left or right")
    for key in ("prompt_key", "chosen_key", "rejected_key", "sample_id_key"):
        if not isinstance(values[key], str) or not values[key].strip():
            raise UnifiedSpecificationError(f"training.{key} must be a non-empty string")
    if (
        len({values[key] for key in ("prompt_key", "chosen_key", "rejected_key", "sample_id_key")})
        != 4
    ):
        raise UnifiedSpecificationError("DPO preference column names must be distinct")
    template = values["apply_chat_template_kwargs"]
    if not isinstance(template, dict) or any(not isinstance(key, str) for key in template):
        raise UnifiedSpecificationError("training.apply_chat_template_kwargs must be a mapping")
    if set(template) & {"tokenize", "add_generation_prompt", "conversation"}:
        raise UnifiedSpecificationError(
            "DPO owns tokenize, add_generation_prompt and conversation template arguments"
        )
    try:
        json.dumps(template, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise UnifiedSpecificationError(
            "Chat template arguments must be finite JSON values"
        ) from exc
    save_freq = values["save_freq"]
    if save_freq != "after_each_epoch" and not (
        type(save_freq) is int and (save_freq == -1 or save_freq > 0)
    ):
        raise UnifiedSpecificationError(
            "training.save_freq must be -1, a positive integer or after_each_epoch"
        )
    keep = values["max_checkpoints"]
    if keep is not None and (type(keep) is not int or keep <= 0):
        raise UnifiedSpecificationError(
            "training.max_checkpoints must be null or a positive integer"
        )
    return values


def dpo_configuration(plan, output):
    training = plan.training
    controls = _dpo_controls(training)
    policy = plan.target.get("model", {}).get("checkpoint_path")
    if "checkpoint" in training and policy is not None:
        raise UnifiedSpecificationError(
            "training.checkpoint duplicates target.model.checkpoint_path"
        )

    import pandas as pd
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf

    from alphahebe.optimization.methods.model.dpo.data import (
        preference_dataset_fingerprint,
        reference_metadata_path,
        reference_model_identity,
    )

    source = Path(training["preference_data"])
    cache = Path(training["reference_cache"])
    if any(not path.is_file() or path.is_symlink() for path in (source, cache)):
        raise UnifiedSpecificationError(
            "DPO preference_data and reference_cache must be parquet files"
        )
    metadata = json.loads(reference_metadata_path(cache).read_text())
    source_frame = pd.read_parquet(source)
    cache_frame = pd.read_parquet(cache)
    columns = [controls[key] for key in ("prompt_key", "chosen_key", "rejected_key")]
    if any(
        column not in frame.columns for frame in (source_frame, cache_frame) for column in columns
    ):
        raise UnifiedSpecificationError("DPO preference files are missing declared columns")
    if len(source_frame) < controls["train_batch_size"]:
        raise UnifiedSpecificationError(
            "DPO preference rows cannot fill training.train_batch_size; "
            "the native loader drops incomplete batches"
        )
    available_steps = controls["total_epochs"] * (len(source_frame) // controls["train_batch_size"])
    if available_steps < controls["total_steps"]:
        raise UnifiedSpecificationError(
            "DPO training.total_epochs cannot supply training.total_steps with these "
            "preference rows and pair batch size; increase epochs or lower total_steps"
        )
    if source_frame[columns].to_json(orient="records") != cache_frame[columns].to_json(
        orient="records"
    ):
        raise UnifiedSpecificationError("DPO cache does not match the declared preference rows")
    fingerprint = preference_dataset_fingerprint(
        cache_frame, **{key: controls[key] for key in ("prompt_key", "chosen_key", "rejected_key")}
    )
    if fingerprint != metadata.get("dataset_fingerprint"):
        raise UnifiedSpecificationError("DPO cache does not match the declared preference data")
    reference = reference_model_identity(
        training["reference_model"], training.get("reference_revision")
    )
    if metadata.get("reference_model_identity") != reference:
        raise UnifiedSpecificationError("DPO reference identity differs from the prepared cache")
    for key in ("max_length", "truncation", "prompt_key", "chosen_key", "rejected_key"):
        if metadata.get(key) != controls[key]:
            raise UnifiedSpecificationError(f"DPO training.{key} differs from the prepared cache")
    if json.dumps(
        metadata.get("apply_chat_template_kwargs"), sort_keys=True, allow_nan=False
    ) != json.dumps(controls["apply_chat_template_kwargs"], sort_keys=True, allow_nan=False):
        raise UnifiedSpecificationError(
            "DPO chat template arguments differ from the prepared cache"
        )
    checkpoint = training.get("checkpoint") or policy
    if not checkpoint:
        raise UnifiedSpecificationError("DPO requires an explicit policy checkpoint")
    with initialize_config_module(
        config_module="alphahebe.backends.verl.configs", version_base=None
    ):
        config = compose(config_name="dpo")
    updates = {
        "model.path": checkpoint,
        "data.train_files": str(cache),
        "alphahebe.dpo.reference_model_path": training["reference_model"],
        "alphahebe.dpo.reference_model_revision": training.get("reference_revision"),
        "trainer.default_local_dir": str(Path(output) / "checkpoints"),
        "trainer.resume_mode": "disable",
        "engine.seed": controls["seed"],
    }
    updates.update({path: controls[key] for key, (path, _) in DPO_CONTROL_BINDINGS.items()})
    for key, value in updates.items():
        # Replace declared mapping owners instead of merging into Hydra's struct
        # defaults. This keeps unknown top-level configuration paths forbidden.
        OmegaConf.update(config, key, value, merge=False)
    return config


def validate_dpo_launch(config):
    """The baseline command supports one explicit torchrun rank, never ambient spawning."""
    required = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}
    if any(os.environ.get(key) != value for key, value in required.items()) or not all(
        os.environ.get(key) for key in ("MASTER_ADDR", "MASTER_PORT")
    ):
        raise UnifiedSpecificationError(
            "DPO requires torchrun --standalone --nproc-per-node=1 around the baseline command; "
            "multi-rank plan publication is not supported"
        )
    output = Path(config.trainer.default_local_dir)
    if output.exists() or output.is_symlink():
        raise UnifiedSpecificationError(
            "DPO requires a fresh checkpoint directory; resume is unsupported"
        )
    if (output.parent / "dpo-dispatch.json").exists():
        raise UnifiedSpecificationError(
            "DPO dispatch already recorded; reconcile instead of rerunning"
        )


def validate_dpo_runtime():
    """Reject the pinned accelerator training route before recording dispatch on Mac."""
    if sys.platform == "darwin":
        raise UnifiedSpecificationError(
            "Pinned verl DPO training requires an accelerator platform that is unavailable "
            "on macOS. Use validate for configuration and the CPU reference-cache producer."
        )


def run_dpo(config):
    from alphahebe.backends.verl.offline.off_policy import main_entry
    from alphahebe.integrations.bindings.huggingface import capture_checkpoint

    validate_dpo_launch(config)
    output = Path(config.trainer.default_local_dir)
    marker = output.parent / "dpo-dispatch.json"
    # Exclusive creation makes retries refuse even after an unknown training failure.
    with marker.open("x") as stream:
        json.dump({"status": "dispatched", "checkpoint_root": str(output)}, stream)
    main_entry(config)
    checkpoints = sorted(output.glob("global_step_*/huggingface"))
    if not checkpoints:
        raise RuntimeError("DPO returned without a fresh loadable checkpoint")
    for path in checkpoints:
        capture_checkpoint(path)
    return {"backend": "verl", "checkpoint_directories": [str(path) for path in checkpoints]}
