"""Adapters from durable records to Learning runtime containers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CORE_ROLLOUT_TENSOR_FIELDS": "alphahebe.integrations.apollo.adapters.dataproto",
    "CaptureDisposition": "alphahebe.integrations.apollo.adapters.schemas",
    "CaptureStatus": "alphahebe.integrations.apollo.adapters.schemas",
    "DataProtoAdapter": "alphahebe.integrations.apollo.adapters.dataproto",
    "DataProtoRestoreError": "alphahebe.integrations.apollo.adapters.dataproto",
    "InferenceCaptureRecord": "alphahebe.integrations.apollo.adapters.schemas",
    "OUTPUT_TO_INPUT_TENSOR_FIELD": "alphahebe.integrations.apollo.adapters.dataproto",
    "ROLLOUT_TENSOR_FIELDS": "alphahebe.integrations.apollo.adapters.rollout_tensors",
    "RolloutTensorError": "alphahebe.integrations.apollo.adapters.rollout_tensors",
    "RolloutDataProtoAdapter": "alphahebe.integrations.apollo.adapters.rollout_dataproto",
    "TurnSegment": "alphahebe.integrations.apollo.adapters.rollout_tensors",
    "assemble_trajectory_row": "alphahebe.integrations.apollo.adapters.rollout_tensors",
    "build_rollout_row": "alphahebe.integrations.apollo.adapters.rollout_tensors",
    "rollout_response_row": "alphahebe.integrations.apollo.adapters.rollout_tensors",
    "stack_to_dataproto": "alphahebe.integrations.apollo.adapters.rollout_tensors",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
