"""Compile the offline preference route to the existing verl DPO entry point."""

from __future__ import annotations

import json
import os
from pathlib import Path

from alphahebe.experiments.unified import UnifiedSpecificationError


def dpo_configuration(plan, output):
    import pandas as pd
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf

    from alphahebe.model_opt_methods.dpo.data import (
        preference_dataset_fingerprint,
        reference_metadata_path,
        reference_model_identity,
    )

    training = plan.training
    allowed = {
        "backend",
        "preference_data",
        "reference_cache",
        "reference_model",
        "reference_revision",
        "checkpoint",
        "total_steps",
        "micro_batch_size",
        "learning_rate",
        "beta",
        "device",
        "seed",
    }
    unknown = set(training) - allowed
    if unknown:
        raise UnifiedSpecificationError(f"Unsupported offline DPO controls: {sorted(unknown)}")
    if training.get("backend", "verl") != "verl":
        raise UnifiedSpecificationError("Offline DPO uses the existing verl backend")
    policy = plan.target.get("model", {}).get("checkpoint_path")
    if "checkpoint" in training and policy is not None:
        raise UnifiedSpecificationError(
            "training.checkpoint duplicates target.model.checkpoint_path"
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
    columns = ["prompt", "chosen", "rejected"]
    if source_frame[columns].to_json(orient="records") != cache_frame[columns].to_json(
        orient="records"
    ):
        raise UnifiedSpecificationError("DPO cache does not match the declared preference rows")
    fingerprint = preference_dataset_fingerprint(
        cache_frame, prompt_key="prompt", chosen_key="chosen", rejected_key="rejected"
    )
    if fingerprint != metadata.get("dataset_fingerprint"):
        raise UnifiedSpecificationError("DPO cache does not match the declared preference data")
    reference = reference_model_identity(
        training["reference_model"], training.get("reference_revision")
    )
    if metadata.get("reference_model_identity") != reference:
        raise UnifiedSpecificationError("DPO reference identity differs from the prepared cache")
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
        "alphahebe.dpo.beta": training.get("beta", 0.1),
        "trainer.default_local_dir": str(Path(output) / "checkpoints"),
        "trainer.resume_mode": "disable",
        "trainer.seed": training.get("seed", 23),
        "trainer.total_training_steps": training.get("total_steps", 2),
        "trainer.device": training.get("device", "cuda"),
        "data.micro_batch_size_per_gpu": training.get("micro_batch_size", 1),
        "optim.lr": training.get("learning_rate", 1e-6),
    }
    for key, value in updates.items():
        OmegaConf.update(config, key, value)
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


def run_dpo(config):
    from alphahebe.backends.verl.off_policy import main_entry
    from alphahebe.integrations.huggingface import capture_checkpoint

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
