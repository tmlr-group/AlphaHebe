"""Execute declared search examples, preserving ordered minibatch observations."""

import concurrent.futures
import copy
from dataclasses import asdict

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.optimization.lifecycle.evaluation.recording import _validate_evidence_identity


class TaskBatchCollector:
    """Compose evaluator-owned per-example collectors and feedback projections.

    ``splits`` maps train/selection to example ID -> (collector, projection).
    The projection receives that example's ExecutionEvidence and returns only
    authorized reflection fields. Selection executions expose scores only.
    Repeated IDs are executed repeatedly, not deduplicated or silently cached.
    Wrap this collector in the ordinary repository/journal collectors for
    durable execution records. Final promotion uses a separate collector.
    """

    def __init__(self, splits, *, identity, max_workers: int = 1):
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if set(splits) != {"train", "selection"} or any(not rows for rows in splits.values()):
            raise ValueError("Declare nonempty train and selection collector mappings")
        for rows in splits.values():
            for key, (collector, project) in rows.items():
                if not isinstance(key, str) or not key or not callable(project):
                    raise ValueError("Invalid task collector/projection")
                if not callable(getattr(collector, "collect", None)):
                    raise TypeError("Task collector must implement collect")
        self.splits = {split: dict(rows) for split, rows in splits.items()}
        self._max_workers = max_workers
        self.identity = {
            "schema": "alphahebe.task-batch.v1",
            "provider": copy.deepcopy(identity),
            "examples": {s: list(rows) for s, rows in self.splits.items()},
        }
        digest(self.identity)
        self._feedback = {}

    def collect_batch(self, version, candidate_id, *, batch, timeout_s=None):
        deadline = Deadline(timeout_s)
        available = self._available(batch)
        if self._max_workers == 1 or len(set(batch.example_ids)) != len(batch.example_ids):

            def evidence():
                for index, task_id in enumerate(batch.example_ids):
                    collector, _ = available[task_id]
                    label = f"{candidate_id}-item-{index}"
                    yield collector.collect(version, label, **deadline.kwargs())

            return self._assemble(version, candidate_id, batch, evidence(), remember=True)

        items = [
            (index, available[task_id][0], f"{candidate_id}-item-{index}")
            for index, task_id in enumerate(batch.example_ids)
        ]
        results = [None] * len(items)
        first_exc = None
        next_pos = 0
        in_flight: dict[concurrent.futures.Future, int] = {}

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self._max_workers, len(items)),
            thread_name_prefix="alphahebe-batch",
        ) as pool:
            while next_pos < len(items) or in_flight:
                while (
                    first_exc is None
                    and next_pos < len(items)
                    and len(in_flight) < self._max_workers
                ):
                    idx, collector, label = items[next_pos]
                    next_pos += 1
                    future = pool.submit(collector.collect, version, label, **deadline.kwargs())
                    in_flight[future] = idx
                if not in_flight:
                    break
                done, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    idx = in_flight.pop(future)
                    try:
                        results[idx] = future.result()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc

        if first_exc is not None:
            raise first_exc
        return self._assemble(version, candidate_id, batch, results, remember=True)

    def _available(self, batch):
        available = self.splits[batch.split]
        if not set(batch.example_ids) <= set(available):
            raise ValueError("Batch contains an unauthorized search example")
        return available

    def reconcile(self, version, candidate_id, *, batch, consume=True):
        """Rebuild a complete ordered batch only from its leaves' owner receipts.

        Check every occurrence before advancing any leaf. Missing receipts leave
        the entire batch unresolved; partial execution is never repeated here.
        Training projections run only after consumption restores owner caches.
        """
        if type(consume) is not bool:
            raise TypeError("consume must be a boolean")
        available = self._available(batch)
        offsets, evidence, owners = {}, [], []
        for index, task_id in enumerate(batch.example_ids):
            collector, _ = available[task_id]
            recover = getattr(collector, "reconcile", None)
            if not callable(recover):
                return None
            offset = offsets.get(id(collector), 0)
            label = f"{candidate_id}-item-{index}"
            saved = recover(version, label, consume=False, **({"offset": offset} if offset else {}))
            if saved is None:
                return None
            evidence.append(saved)
            owners.append((recover, label))
            offsets[id(collector)] = offset + 1
        result = self._assemble(version, candidate_id, batch, evidence, remember=False)
        if consume:
            for (recover, label), expected in zip(owners, evidence, strict=True):
                restored = recover(version, label)
                if restored != expected:
                    raise ValueError("Batch owner receipt changed during reconciliation")
            self._assemble(version, candidate_id, batch, evidence, remember=True)
        return result

    def _assemble(self, version, candidate_id, batch, evidence_rows, *, remember):
        available = self._available(batch)
        observations, scores, refs, costs = [], [], [], []
        for index, (task_id, evidence) in enumerate(
            zip(batch.example_ids, evidence_rows, strict=True)
        ):
            _, project = available[task_id]
            label = f"{candidate_id}-item-{index}"
            _validate_evidence_identity(evidence, version, label)
            if evidence.status != "complete":
                raise RuntimeError(evidence.error or "Batch example failed")
            row = project(evidence) if remember and batch.split == "train" else {}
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
        feedback = {
            "artifact_digest": version.artifact_digest,
            "score": mean,
            "batch": asdict(batch),
            "scores": scores,
            "examples": observations,
            "evidence_ids": refs,
        }
        if remember:
            self._feedback[candidate_id] = feedback
        return result

    def feedback(self, trial):
        row = self._feedback[trial.candidate_id]
        if row["artifact_digest"] != trial.artifact_digest or row["score"] != trial.score:
            raise ValueError("Batch feedback does not match its execution")
        return copy.deepcopy(row)
