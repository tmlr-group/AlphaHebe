"""Machine-readable JSON encoding for the improver records.

``encode``/``decode`` are the canonical wire format for the improver
contracts: nested records round-trip losslessly (tuples, frozensets and
frozen mappings become JSON arrays/objects and are restored), and digests are
preserved — ``decode(encode(plan)).digest == plan.digest``. The walkthrough's
pretty printing uses this encoder, so its output is loadable rather than
display-only ``str()`` noise.
"""

from __future__ import annotations

from collections.abc import Mapping

from alphahebe._internal.immutable import FrozenMapping
from alphahebe.optimization.lifecycle.contracts.improvement import (
    DataReference,
    DiagnosticRequest,
    ExecutionReference,
    ImprovementBudget,
    ImprovementJob,
    ImprovementPlan,
    JobUsage,
    MethodCapability,
    MethodPrerequisite,
    Observation,
    TrajectoryReference,
    ValidationPlan,
)
from alphahebe.optimization.lifecycle.contracts.training import TrainingCost

_RECORD_TYPES: dict[str, type] = {
    "observation": Observation,
    "execution_reference": ExecutionReference,
    "trajectory_reference": TrajectoryReference,
    "method_capability": MethodCapability,
    "method_prerequisite": MethodPrerequisite,
    "improvement_plan": ImprovementPlan,
    "improvement_budget": ImprovementBudget,
    "improvement_job": ImprovementJob,
    "validation_plan": ValidationPlan,
    "data_reference": DataReference,
    "job_usage": JobUsage,
    "diagnostic_request": DiagnosticRequest,
}

_NESTED_FIELDS: dict[type, dict[str, type]] = {
    Observation: {
        "executions": ExecutionReference,
        "trajectories": TrajectoryReference,
    },
    MethodCapability: {"prerequisites": MethodPrerequisite},
    ImprovementPlan: {
        "data_refs": DataReference,
        "budget": ImprovementBudget,
        "validation": ValidationPlan,
    },
    DiagnosticRequest: {"budget": ImprovementBudget},
    ImprovementJob: {"cost": TrainingCost, "usage": JobUsage},
}

_SEQUENCE_FIELDS = frozenset(
    {
        (Observation, "permitted_measurements"),
        (Observation, "errors"),
        (ImprovementPlan, "evidence_refs"),
        (ImprovementJob, "artifacts"),
        (ImprovementJob, "measurement_refs"),
    }
)

_SET_FIELDS = frozenset({(MethodCapability, "supported_artifacts")})


def encode(record: object) -> dict[str, object]:
    """Encode one improver record (or nested value) to a JSON-ready dict."""

    kind = _type_name(record)
    if kind is None:
        return _encode_value(record)
    from dataclasses import asdict

    return {"record": kind, "data": _encode_value(asdict(record))}


def decode(payload: Mapping[str, object]) -> object:
    """Rebuild a record from :func:`encode` output, preserving digests."""

    if not isinstance(payload, Mapping) or "record" not in payload or "data" not in payload:
        raise ValueError("payload must be an encode() record")
    record_type = _RECORD_TYPES.get(str(payload["record"]))
    if record_type is None:
        raise ValueError(f"unknown record type {payload['record']!r}")
    fields = dict(_decode_value(payload["data"]))
    for field, nested in _NESTED_FIELDS.get(record_type, {}).items():
        value = fields.get(field)
        if value is None:
            continue
        if isinstance(value, list):
            fields[field] = tuple(
                nested(**item) if isinstance(item, dict) else item for item in value
            )
        elif isinstance(value, dict):
            fields[field] = nested(**value)
    for owner, field in _SEQUENCE_FIELDS:
        if record_type is owner and isinstance(fields.get(field), list):
            fields[field] = tuple(fields[field])
    for owner, field in _SET_FIELDS:
        if record_type is owner and isinstance(fields.get(field), list):
            fields[field] = frozenset(fields[field])
    return record_type(**fields)


def _type_name(value: object) -> str | None:
    for name, record_type in _RECORD_TYPES.items():
        if type(value) is record_type:
            return name
    return None


def _encode_value(value: object) -> object:
    if isinstance(value, FrozenMapping) or isinstance(value, Mapping):
        return {key: _encode_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_encode_value(item) for item in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    from dataclasses import asdict, is_dataclass

    if is_dataclass(value):
        return {key: _encode_value(item) for key, item in asdict(value).items()}
    raise ValueError(f"{type(value).__name__} is not serializable")


def _decode_value(value: object) -> object:
    if isinstance(value, dict):
        return {key: _decode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    return value


def dumps(record: object) -> str:
    import json

    return json.dumps(encode(record), sort_keys=True, indent=2, allow_nan=False)


__all__ = ["decode", "dumps", "encode"]
