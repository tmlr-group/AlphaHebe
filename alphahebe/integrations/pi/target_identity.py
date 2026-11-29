"""Exact Pi target configuration and executable-identity comparison."""

from __future__ import annotations

import copy
import shutil
from dataclasses import asdict
from pathlib import Path

from alphahebe.integrations.pi import PiOptimizerConfig


def _pi_config(model):
    if not isinstance(model, dict) or model.get("backend") != "pi":
        raise ValueError("Native Pi recipes require models.target.backend=pi")
    values = {key: value for key, value in model.items() if key not in {"backend", "options"}}
    return PiOptimizerConfig(**{**values, **model.get("options", {})})


def _target(model):
    config = _pi_config(model)
    if config.isolate_process_group or not config.require_tool_call:
        raise ValueError(
            "Native target options require isolate_process_group=false and require_tool_call=true"
        )
    if config.timeout_seconds is None:
        raise ValueError("Native target sessions require a finite configured timeout_seconds")
    return config


def _source_target(model):
    config = _pi_config(model)
    if config.isolate_process_group or config.require_tool_call:
        raise ValueError(
            "Source Pi target requires isolate_process_group=false and require_tool_call=false; "
            "source submit is distinct from a model tool call"
        )
    if config.timeout_seconds is None:
        raise ValueError("Source Pi requires a finite whole-target timeout_seconds")
    return config


def pi_model_identity(*, executor, model):
    """Prove the complete effective Pi binding, including executable aliases."""
    return _model_identity(_target(model), executor, model)


def pi_source_model_identity(*, executor, model):
    return _model_identity(_source_target(model), executor, model)


def _model_identity(target, executor, model):
    expected, actual = asdict(target), asdict(executor.target)
    for value in (expected, actual):
        value["node"] = str(Path(shutil.which(value["node"]) or value["node"]).resolve())
        for key in ("sdk_path", "codex_auth_file"):
            if value[key] is not None:
                value[key] = str(Path(value[key]).resolve())
    if expected != actual:
        raise ValueError(
            "Native Pi executor does not honor the declared target model configuration"
        )
    # A bare executable name and its verified absolute resolution are equivalent;
    # the resolved path remains independently recorded in executor.identity.
    return copy.deepcopy(model)
