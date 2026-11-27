"""Search-visible feedback with no protected-evaluator payload."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from alphahebe.optimization.evidence.execution import ExecutionEvidence


class SearchNoSubmission(ValueError):
    """A completed search attempt has no answer to rank or promote."""


def training_rationale(
    record: Mapping[str, Any], *, field: str, source: str, record_id: str
) -> dict[str, Any]:
    """Project a caller-authorized annotation, preserving its exact text.

    The composition must join by verified task identity and attach this only to
    training feedback after target execution, never to public task inputs.
    ``source`` should identify the immutable dataset/version. This function does
    not grant access to a dataset or decide whether its annotation is correct.
    Missing annotations remain explicit; malformed annotations fail loudly.
    """
    if not isinstance(record, Mapping):
        raise TypeError("annotation record must be a mapping")
    for name, value in (("field", field), ("source", source), ("record_id", record_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonempty")
    text = record.get(field)
    if text is not None and not isinstance(text, str):
        raise TypeError("training rationale must be text or null")
    status = "missing" if text is None else "present" if text.strip() else "empty"
    return {
        "schema": "alphahebe.training-rationale.v1",
        "status": status,
        "text": text,
        "source": source,
        "source_field": field,
        "record_id": record_id,
    }


@dataclass(frozen=True, slots=True)
class SearchTrialFeedback:
    """The deliberately narrow result exposed to an optimizer."""

    candidate_id: str
    artifact_digest: str
    score: float
    cost_seconds: float = 0.0
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("candidate_id", "artifact_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        for name in ("score", "cost_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.cost_seconds < 0:
            raise ValueError("cost_seconds must be non-negative")
        if not isinstance(self.diagnostics, Mapping):
            raise TypeError("diagnostics must be a mapping")

    @classmethod
    def from_execution(cls, evidence: ExecutionEvidence) -> SearchTrialFeedback:
        """Project complete execution evidence onto the optimizer-visible surface."""

        if evidence.status != "complete" or evidence.score is None:
            raise ValueError(evidence.error or "search trial did not complete")
        if not evidence.artifact_digest:
            raise ValueError("search trial has no artifact digest")
        return cls(
            candidate_id=evidence.candidate_id,
            artifact_digest=evidence.artifact_digest,
            score=evidence.score,
            cost_seconds=evidence.cost.wall_seconds,
        )


__all__ = ["SearchNoSubmission", "SearchTrialFeedback", "training_rationale"]
