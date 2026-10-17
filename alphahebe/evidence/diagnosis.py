"""Evidence-linked search hypotheses; structural validity is not causal proof."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Diagnosis:
    diagnosis_id: str
    candidate_id: str
    artifact_digest: str
    evidence_ids: tuple[str, ...]
    finding: str
    hypothesis: str
    proposed_change: str
    validation_plan: str

    def __post_init__(self):
        for name in (
            "diagnosis_id",
            "candidate_id",
            "artifact_digest",
            "finding",
            "hypothesis",
            "proposed_change",
            "validation_plan",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonempty")
        if not self.evidence_ids or any(
            not isinstance(ref, str) or not ref.strip() for ref in self.evidence_ids
        ):
            raise ValueError("Diagnosis requires explicit evidence references")

    def to_record(self):
        return asdict(self)
