"""Provider-neutral records for evidence-backed optimization diagnosis."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

DIAGNOSTIC_TRACE_SCHEMA_VERSION = 1
DIAGNOSIS_RUN_SCHEMA_VERSION = 1
_DIAGNOSIS_STATUSES = frozenset({"complete", "partial", "unavailable"})


@dataclass(frozen=True, slots=True)
class DiagnosticTrace:
    """One oracle-blind task execution ready for a diagnosis provider.

    The record deliberately matches AdaMAST's public native trace shape without
    importing AdaMAST. Application composition owns conversion from a concrete
    execution provider; AlphaHebe owns only this provider-neutral result.
    """

    problem_id: str
    task: str
    raw_trajectory: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.problem_id, str) or not self.problem_id.strip():
            raise ValueError("problem_id must be a non-empty string")
        if not isinstance(self.task, str):
            raise TypeError("task must be a string")
        if not isinstance(self.raw_trajectory, str) or not self.raw_trajectory.strip():
            raise ValueError("raw_trajectory must be a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, where="diagnostic trace metadata"),
        )

    def to_adamast_record(self) -> dict[str, Any]:
        """Return AdaMAST's dependency-free native JSON record."""

        return {
            "problem_id": self.problem_id,
            "task": self.task,
            "raw_trajectory": self.raw_trajectory,
            "metadata": _thaw_json(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class TaxonomySnapshot:
    """Identity of the exact taxonomy pinned to one diagnosis iteration."""

    taxonomy_id: str
    iteration_id: str
    content_sha256: str
    artifact_ref: str

    def __post_init__(self) -> None:
        for name in ("taxonomy_id", "iteration_id", "artifact_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not _is_sha256(self.content_sha256):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")

    def to_record(self) -> dict[str, str]:
        return {
            "taxonomy_id": self.taxonomy_id,
            "iteration_id": self.iteration_id,
            "content_sha256": self.content_sha256,
            "artifact_ref": self.artifact_ref,
        }


@dataclass(frozen=True, slots=True)
class TraceDiagnosis:
    """Validated zero-or-more failure-mode assignments for one trace."""

    trace_id: str
    failure_modes: tuple[Mapping[str, Any], ...] = ()
    none_apply: bool = False
    judge_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError("trace_id must be a non-empty string")
        if not isinstance(self.none_apply, bool):
            raise TypeError("none_apply must be a boolean")
        if self.failure_modes and self.none_apply:
            raise ValueError("none_apply cannot be true when failure modes are present")
        if not self.failure_modes and not self.none_apply:
            raise ValueError("a diagnosis must contain failure modes or set none_apply")

        frozen_modes: list[Mapping[str, Any]] = []
        for index, mode in enumerate(self.failure_modes):
            if not isinstance(mode, Mapping):
                raise TypeError(f"failure_modes[{index}] must be a mapping")
            code = mode.get("code")
            evidence = mode.get("evidence")
            if not isinstance(code, str) or not code.strip():
                raise ValueError(f"failure_modes[{index}].code must be non-empty")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"failure_modes[{index}].evidence must be non-empty")
            frozen_modes.append(_freeze_json_mapping(mode, where=f"failure_modes[{index}]"))
        object.__setattr__(self, "failure_modes", tuple(frozen_modes))
        object.__setattr__(
            self,
            "judge_metadata",
            _freeze_json_mapping(self.judge_metadata, where="judge_metadata"),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "failure_modes": [_thaw_json(mode) for mode in self.failure_modes],
            "none_apply": self.none_apply,
            "judge_metadata": _thaw_json(self.judge_metadata),
        }


@dataclass(frozen=True, slots=True)
class DiagnosisRun:
    """One honest result from an optional diagnosis backend."""

    iteration_id: str
    status: str
    reason: str
    taxonomy: TaxonomySnapshot | None = None
    diagnoses: tuple[TraceDiagnosis, ...] = ()
    failed_trace_ids: tuple[str, ...] = ()
    artifacts: Mapping[str, str] = field(default_factory=dict)
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = DIAGNOSIS_RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.iteration_id, str) or not self.iteration_id.strip():
            raise ValueError("iteration_id must be a non-empty string")
        if self.status not in _DIAGNOSIS_STATUSES:
            raise ValueError("status must be 'complete', 'partial', or 'unavailable'")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")
        if self.schema_version != DIAGNOSIS_RUN_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {DIAGNOSIS_RUN_SCHEMA_VERSION}")
        if self.taxonomy is not None and not isinstance(self.taxonomy, TaxonomySnapshot):
            raise TypeError("taxonomy must be a TaxonomySnapshot or None")

        if self.taxonomy is not None and self.taxonomy.iteration_id != self.iteration_id:
            raise ValueError("taxonomy belongs to a different iteration")

        diagnoses = tuple(self.diagnoses)
        for index, diagnosis in enumerate(diagnoses):
            if not isinstance(diagnosis, TraceDiagnosis):
                raise TypeError(f"diagnoses[{index}] must be a TraceDiagnosis")
        failed_trace_ids = tuple(self.failed_trace_ids)
        for index, trace_id in enumerate(failed_trace_ids):
            if not isinstance(trace_id, str) or not trace_id.strip():
                raise ValueError(f"failed_trace_ids[{index}] must be non-empty")

        if self.status == "complete" and (self.taxonomy is None or failed_trace_ids):
            raise ValueError("complete diagnosis requires a taxonomy and no failed traces")
        if self.status == "unavailable" and diagnoses:
            raise ValueError("unavailable diagnosis cannot contain completed diagnoses")

        diagnosis_ids = [diagnosis.trace_id for diagnosis in diagnoses]
        if len(diagnosis_ids) != len(set(diagnosis_ids)):
            raise ValueError("diagnoses must contain unique trace IDs")
        if len(failed_trace_ids) != len(set(failed_trace_ids)):
            raise ValueError("failed_trace_ids must be unique")
        overlap = set(diagnosis_ids).intersection(failed_trace_ids)
        if overlap:
            raise ValueError(f"trace IDs cannot be both diagnosed and failed: {sorted(overlap)!r}")

        object.__setattr__(self, "diagnoses", diagnoses)
        object.__setattr__(self, "failed_trace_ids", failed_trace_ids)
        frozen_artifacts = _freeze_json_mapping(self.artifacts, where="artifacts")
        if not all(isinstance(value, str) for value in frozen_artifacts.values()):
            raise TypeError("artifact references must be strings")
        object.__setattr__(self, "artifacts", frozen_artifacts)
        object.__setattr__(
            self,
            "backend_metadata",
            _freeze_json_mapping(self.backend_metadata, where="backend_metadata"),
        )

    def to_record(self) -> dict[str, Any]:
        """Return the versioned JSON shape persisted by composition adapters."""

        return {
            "schema_version": self.schema_version,
            "iteration_id": self.iteration_id,
            "status": self.status,
            "reason": self.reason,
            "taxonomy": self.taxonomy.to_record() if self.taxonomy else None,
            "diagnoses": [diagnosis.to_record() for diagnosis in self.diagnoses],
            "failed_trace_ids": list(self.failed_trace_ids),
            "artifacts": _thaw_json(self.artifacts),
            "backend_metadata": _thaw_json(self.backend_metadata),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> DiagnosisRun:
        """Validate a persisted run without importing its diagnosis provider."""
        if not isinstance(record, Mapping):
            raise TypeError("diagnosis run record must be a mapping")
        if record.get("schema_version") != DIAGNOSIS_RUN_SCHEMA_VERSION:
            raise ValueError("unsupported or missing diagnosis run schema_version")
        values = dict(record)
        taxonomy = values.get("taxonomy")
        values["taxonomy"] = TaxonomySnapshot(**taxonomy) if taxonomy is not None else None
        diagnoses = values.get("diagnoses", ())
        if not isinstance(diagnoses, (tuple, list)):
            raise TypeError("persisted diagnoses must be a list")
        values["diagnoses"] = tuple(TraceDiagnosis(**item) for item in diagnoses)
        return cls(**values)


def _freeze_json_mapping(value: Mapping[str, Any], *, where: str) -> Mapping[str, Any]:
    frozen = _freeze_json(value, where=where)
    if not isinstance(frozen, Mapping):  # pragma: no cover - caller fixes the root type
        raise TypeError(f"{where} must be a mapping")
    return frozen


def _freeze_json(value: Any, *, where: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        try:
            json.dumps(value, allow_nan=False)
        except ValueError as exc:
            raise ValueError(f"{where} must contain finite JSON numbers") from exc
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{where} keys must be strings")
            frozen[key] = _freeze_json(item, where=f"{where}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, where=f"{where}[{index}]") for index, item in enumerate(value)
        )
    raise TypeError(f"{where} contains non-JSON value {type(value).__name__}")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
