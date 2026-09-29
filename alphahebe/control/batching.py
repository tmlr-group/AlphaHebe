"""Execute declared search examples, preserving ordered minibatch observations."""

import copy
from dataclasses import asdict

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest
from alphahebe.control.recording import _validate_evidence_identity
from alphahebe.evidence import ExecutionCost, ExecutionEvidence


class TaskBatchCollector:
    """Compose evaluator-owned per-example collectors and feedback projections.

    ``splits`` maps train/selection to example ID -> (collector, projection).
    The projection receives that example's ExecutionEvidence and returns only
    authorized reflection fields. Selection executions expose scores only.
    Repeated IDs are executed repeatedly, not deduplicated or silently cached.
    Wrap this collector in the ordinary repository/journal collectors for
    durable execution records. Final promotion uses a separate collector.
    """

    def __init__(self, splits, *, identity):
        if set(splits) != {"train", "selection"} or any(not rows for rows in splits.values()):
            raise ValueError("Declare nonempty train and selection collector mappings")
        for rows in splits.values():
            for key, (collector, project) in rows.items():
                if not isinstance(key, str) or not key or not callable(project):
                    raise ValueError("Invalid task collector/projection")
                if not callable(getattr(collector, "collect", None)):
                    raise TypeError("Task collector must implement collect")
        self.splits = {split: dict(rows) for split, rows in splits.items()}
        self.identity = {
            "schema": "alphahebe.task-batch.v1",
            "provider": copy.deepcopy(identity),
            "examples": {s: list(rows) for s, rows in self.splits.items()},
        }
        digest(self.identity)
        self._feedback = {}

    def collect_batch(self, version, candidate_id, *, batch, timeout_s=None):
        deadline = Deadline(timeout_s)
        available = self.splits[batch.split]
        if not set(batch.example_ids) <= set(available):
            raise ValueError("Batch contains an unauthorized search example")
        observations, scores, refs, costs = [], [], [], []
        for index, task_id in enumerate(batch.example_ids):
            collector, project = available[task_id]
            label = f"{candidate_id}-item-{index}"
            evidence = collector.collect(version, label, **deadline.kwargs())
            _validate_evidence_identity(evidence, version, label)
            if evidence.status != "complete":
                raise RuntimeError(evidence.error or "Batch example failed")
            row = project(evidence) if batch.split == "train" else {}
            if not isinstance(row, dict) or set(row) & {"task_id", "score", "evidence_id"}:
                raise ValueError("Projection must not override batch-owned identity or score")
            ref = f"batch-example://{digest(asdict(evidence))}"
            observations.append(
                {
                    **copy.deepcopy(row),
                    "task_id": task_id,
                    "score": evidence.score,
                    "evidence_id": ref,
                }
            )
            scores.append(evidence.score)
            refs.append(ref)
            costs.append(asdict(evidence.cost))
        mean = sum(scores) / len(scores)
        result = ExecutionEvidence(
            candidate_id=candidate_id,
            status="complete",
            artifact_digest=version.artifact_digest,
            execution_digest=digest({"batch": asdict(batch), "observations": refs}),
            evaluator_digest=digest(self.identity),
            score=mean,
            rewards=tuple(scores),
            trajectory_refs=tuple(refs),
            cost=ExecutionCost(**{key: sum(row[key] for row in costs) for key in costs[0]}),
        )
        self._feedback[candidate_id] = {
            "artifact_digest": version.artifact_digest,
            "score": mean,
            "batch": asdict(batch),
            "scores": scores,
            "examples": observations,
            "evidence_ids": refs,
        }
        return result

    def feedback(self, trial):
        row = self._feedback[trial.candidate_id]
        if row["artifact_digest"] != trial.artifact_digest or row["score"] != trial.score:
            raise ValueError("Batch feedback does not match its execution")
        return copy.deepcopy(row)
