"""Opt-in, evidence-bound restart of the fixed optimization lifecycle."""

import json
from copy import deepcopy
from dataclasses import asdict

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest, write_json
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.optimization.lifecycle.evaluation.recording import (
    _evidence_digest,
    _persist,
    _validate_evidence_identity,
)


class JournalEvidenceCollector:
    """Cache completed evidence without replaying or rewriting an execution.

    The wrapped collector remains responsible for durable execution reservations.
    An identity-bound receipt covers a returned result whose outer journal save
    was interrupted. Missing/in-flight records are not retried automatically.
    """

    def __init__(
        self,
        collector,
        journal,
        repository,
        run_id,
        authority,
        access_token=None,
        *,
        run_budget=None,
        measurement_count=1,
        attempts_per_sample=1,
        linked_recovery=None,
        reconcile_failed_search=False,
    ):
        self.collector, self.journal, self.repository = collector, journal, repository
        self.run_id, self.authority = run_id, authority
        self.evidence = {}
        self.access_token = access_token
        self.run_budget, self.measurement_count = run_budget, measurement_count
        self.attempts_per_sample = attempts_per_sample
        self.linked_recovery = linked_recovery
        self.reconcile_failed_search = reconcile_failed_search

    def collect(self, version, candidate_id, *, timeout_s=None):
        return self._collect(version, candidate_id, timeout_s=timeout_s)

    def collect_batch(self, version, candidate_id, *, batch, timeout_s=None):
        if self.authority != "search":
            raise ValueError("Batch selection is available only to search")
        return self._collect(version, candidate_id, batch=batch, timeout_s=timeout_s)

    def _collect(self, version, candidate_id, *, batch=None, timeout_s=None):
        deadline = Deadline(timeout_s)
        request = self._request(version, candidate_id, batch)

        def execute():
            execution_deadline = deadline
            if self.run_budget is not None:
                remaining = self.run_budget.reserve(
                    self.authority + "_measurements",
                    self.measurement_count
                    if batch is None
                    else len(batch.example_ids) * self.attempts_per_sample,
                    **deadline.kwargs(),
                )
                execution_deadline = Deadline(remaining)
            evidence = (
                self.collector.collect(version, candidate_id, **execution_deadline.kwargs())
                if batch is None
                else self.collector.collect_batch(
                    version, candidate_id, batch=batch, **execution_deadline.kwargs()
                )
            )
            if self.run_budget is not None:
                self.run_budget.remaining()
            self._validate_execution(evidence, version, candidate_id, batch)
            raw = asdict(evidence)
            state = {
                "schema": "alphahebe.execution-receipt.v1",
                "owner": self._receipt_owner(),
                "request": request,
                "result": raw,
            }
            _persist(
                write_json, self._receipt_path(request), {"state": state, "digest": digest(state)}
            )
            return raw

        raw = self.journal.call(
            request,
            execute,
            reconcile=lambda recorded: self._reconciled_result(
                recorded, version, candidate_id, batch
            ),
        )
        evidence = self._decode_evidence(raw)
        self._validate_execution(evidence, version, candidate_id, batch)
        self.evidence[candidate_id] = evidence
        return evidence

    def reconcile(
        self, version, candidate_id, *, batch=None, consume=True, offset=0
    ) -> ExecutionEvidence | None:
        """Consume only an existing call result; never dispatch an evaluation.

        Returns None without advancing the journal when the pending dispatch has
        no successful canonical receipt. With consume=False it only inspects the
        recorded result, leaving the cursor and pending call unchanged. The
        controller must reapply its current authorized training-feedback
        projection to returned evidence.

        A composite batch may peek at later occurrences with ``offset`` before
        consuming any of them. Offsets never permit dispatch or skip consumption.
        """
        if type(consume) is not bool:
            raise TypeError("consume must be a boolean")
        if type(offset) is not int or offset < 0 or consume and offset:
            raise ValueError("offset must be nonnegative and is available only for peeking")
        if batch is not None and self.authority != "search":
            raise ValueError("Batch selection is available only to search")
        request = self._request(version, candidate_id, batch)
        calls = self.journal.state["calls"]
        index = self.journal.cursor + offset
        if index >= len(calls):
            return None
        record = calls[index]
        if digest(record["request"]) != digest(request):
            raise ValueError("Search replay call differs from its recorded identity")
        recovered = None
        if record["status"] == "pending":
            recovered = self._reconciled_result(request, version, candidate_id, batch)
            if recovered is None:
                return None
            raw = recovered["result"]
        elif record["status"] == "complete":
            raw = record["result"]
        else:
            raise RuntimeError("Search dispatch is unresolved; refusing to repeat it")
        evidence = self._decode_evidence(raw)
        self._validate_execution(evidence, version, candidate_id, batch)
        if not consume:
            return evidence

        def refuse_dispatch():
            raise RuntimeError("Execution reconciliation cannot dispatch an evaluation")

        self.journal.call(request, refuse_dispatch, reconcile=lambda _: recovered)
        self.evidence[candidate_id] = evidence
        return evidence

    def _request(self, version, candidate_id, batch):
        request = {
            "version": version.version_id,
            "digest": version.artifact_digest,
            "candidate_id": candidate_id,
            "authority": self.authority,
            **({"batch": asdict(batch)} if batch is not None else {}),
        }
        return json.loads(json.dumps(request, allow_nan=False))

    def _receipt_owner(self):
        return {
            "run_id": self.run_id,
            "authority": self.authority,
            "journal_identity": digest(self.journal.state["identity"]),
        }

    def _receipt_path(self, request):
        return (
            self.journal.path.parent
            / f"{self.journal.path.stem}-receipts"
            / f"{digest(request)}.json"
        )

    def _reconciled_result(self, request, version, candidate_id, batch):
        path = self._receipt_path(request)
        if not path.exists():
            return None
        saved = json.loads(path.read_text())
        state = saved["state"]
        if digest(state) != saved["digest"]:
            raise ValueError("Execution receipt digest mismatch")
        if (
            state["schema"] != "alphahebe.execution-receipt.v1"
            or digest(state["owner"]) != digest(self._receipt_owner())
            or digest(state["request"]) != digest(request)
        ):
            raise ValueError("Execution receipt identity mismatch")
        evidence = self._decode_evidence(state["result"])
        self._validate_execution(evidence, version, candidate_id, batch)
        if evidence.status != "complete" and not (
            self.reconcile_failed_search
            and self.authority == "search"
            and evidence.status == "failed"
        ):
            return None
        return {"request": request, "result": state["result"]}

    @staticmethod
    def _decode_evidence(raw):
        raw = deepcopy(raw)
        raw["cost"] = ExecutionCost(**raw["cost"])
        for key in ("rewards", "successes", "trajectory_refs"):
            raw[key] = tuple(raw[key])
        return ExecutionEvidence(**raw)

    def _validate_execution(self, evidence, version, candidate_id, batch):
        _validate_evidence_identity(evidence, version, candidate_id)
        execution = self._execution(candidate_id)
        if self.authority == "promotion":
            execution = self.repository.get_protected_execution(
                execution.execution_id, access_token=self.access_token
            )
        recorded = (
            execution.evidence_ref
            if self.authority == "search"
            else execution.protected_evidence_ref
        )
        expected_status = "complete" if evidence.status == "complete" else "failed"
        if (
            execution.artifact_version_id != version.version_id
            or execution.status != expected_status
            or digest(deepcopy(execution.envelope.get("batch")))
            != digest(asdict(batch) if batch is not None else None)
        ):
            raise ValueError("Cached evidence requires a matching terminal execution")
        if not recorded or recorded.rsplit("/", 1)[-1] != _evidence_digest(evidence):
            raise ValueError("Cached evidence differs from durable execution")

    def _execution(self, candidate_id):
        linked_recovery = self.linked_recovery
        if isinstance(linked_recovery, list):
            matches = [item for item in linked_recovery if item["candidate_id"] == candidate_id]
            if len(matches) > 1:
                raise ValueError("Multiple linked recoveries for one candidate")
            linked_recovery = matches[0] if matches else None
        if linked_recovery is not None and candidate_id == linked_recovery["candidate_id"]:
            original = self.repository.get_execution(linked_recovery["original_execution_id"])
            linked = self.repository.get_execution(linked_recovery["linked_execution_id"])
            originals = [
                execution
                for execution in self.repository.list_executions(self.run_id)
                if execution.envelope.get("authority") == self.authority
                and execution.envelope.get("candidate_id") == candidate_id
                and execution.replay_of_execution_id is None
            ]
            if (
                len(originals) != 1
                or originals[0].execution_id != original.execution_id
                or self.authority != "search"
                or original.run_id != self.run_id
                or original.status != "failed"
                or original.envelope.get("candidate_id") != candidate_id
                or original.envelope.get("authority") != self.authority
                or linked.run_id != self.run_id
                or linked.replay_of_execution_id != original.execution_id
                or linked.artifact_version_id != original.artifact_version_id
                or linked.envelope.get("candidate_id") != candidate_id
                or linked.envelope.get("authority") != self.authority
            ):
                raise ValueError("Linked recovery execution does not match its failed original")
            return linked
        matches = [
            e
            for e in self.repository.list_executions(self.run_id)
            if e.envelope.get("authority") == self.authority
            and e.envelope.get("candidate_id") == candidate_id
            # Replays retain the same envelope but are separate executions,
            # never the dispatch whose evidence was cached in this call journal.
            and e.replay_of_execution_id is None
        ]
        if len(matches) != 1:
            raise ValueError("Expected exactly one recorded execution")
        return matches[0]

    def execution_id_for(self, candidate_id):
        return self._execution(candidate_id).execution_id
