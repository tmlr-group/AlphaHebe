"""Measure checkpoints and assess frozen checks on authorized search observations."""

from __future__ import annotations

import json

from alphahebe.optimization.evidence.repair import assess_checks


class ModelAcceptance:
    """Return actual measurements; search decides admission and repair continuation."""

    def __init__(self, collector, project, task_ids):
        self.collector = collector
        self.project = project
        self.task_ids = task_ids

    def collect(self, version, candidate_id):
        return self.collector.collect(version, candidate_id)

    def project_evidence(self, evidence, checkpoint):
        checkpoint.resolve_directory()
        if evidence.status != "complete":
            raise RuntimeError("Model search evaluation failed; no passing observation")
        projected = json.loads(json.dumps(self.project(evidence), allow_nan=False))
        if not isinstance(projected, dict) or set(projected) != {"examples", "evidence_ids"}:
            raise ValueError("Training projection must return examples and evidence_ids only")
        examples, refs = projected["examples"], projected["evidence_ids"]
        if (
            not isinstance(examples, list)
            or not isinstance(refs, list)
            or len(examples) != len(self.task_ids)
            or len(refs) != len(examples)
            or any(not isinstance(ref, str) or not ref for ref in refs)
            or len(set(refs)) != len(refs)
            or any(
                not isinstance(example, dict) or "public_input" not in example
                for example in examples
            )
            or tuple(example.get("task_id") for example in examples) != self.task_ids
        ):
            raise ValueError("Training observations must match the fixed ordered search tasks")
        return projected

    def assess(self, checks, projected):
        return assess_checks(checks, projected)
