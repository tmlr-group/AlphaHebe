"""Evidence-bound model diagnoses and repair expectations before training."""

from __future__ import annotations

import copy

from alphahebe.optimization.evidence.diagnosis import Diagnosis
from alphahebe.optimization.evidence.repair import bind_checks


class ModelDiagnosis:
    """Use only authorized search feedback; search owns candidate eligibility."""

    def __init__(self, feedback, diagnoses):
        self.feedback = feedback
        self.diagnoses = diagnoses

    def read_evidence(self, candidate_id):
        if candidate_id not in self.feedback:
            raise ValueError("Candidate has no successful authorized search evidence")
        return copy.deepcopy(self.feedback[candidate_id])

    def record(self, candidate_id, artifact_digest, evidence_ids, **claims):
        evidence = self.feedback[candidate_id]
        if not isinstance(evidence_ids, list) or len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("Diagnosis needs unique training evidence references")
        if not set(evidence_ids) <= set(evidence["evidence_ids"]):
            raise ValueError("Diagnosis references must belong to this parent's training evidence")
        name = f"diagnosis-{len(self.diagnoses) + 1:04d}"
        diagnosis = Diagnosis(
            name, candidate_id, artifact_digest, tuple(evidence_ids), **claims
        ).to_record()
        self.diagnoses[name] = diagnosis
        return diagnosis

    def record_checks(self, diagnosis_id, checks):
        diagnosis = self.diagnoses[diagnosis_id]
        if diagnosis.get("frozen"):
            raise ValueError("Repair expectations are frozen before training dispatch")
        evidence = self.feedback[diagnosis["candidate_id"]]
        bound = bind_checks(checks, evidence, diagnosis["evidence_ids"])
        if not any(check["kind"] == "repair" for check in bound):
            raise ValueError("Diagnosed training requires at least one repair expectation")
        diagnosis["repair_checks"] = bound
        return diagnosis

    def require_training_checks(self, parent_id, diagnosis_id):
        diagnosis = self.diagnoses[diagnosis_id]
        if diagnosis["candidate_id"] != parent_id or not diagnosis.get("repair_checks"):
            raise ValueError("Training requires this parent's diagnosis and frozen output checks")

    def freeze(self, diagnosis_id):
        diagnosis = self.diagnoses[diagnosis_id]
        diagnosis["frozen"] = True
        return diagnosis
