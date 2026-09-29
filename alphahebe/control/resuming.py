"""Opt-in, evidence-bound restart of the fixed optimization lifecycle."""

from copy import deepcopy
from dataclasses import asdict

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest
from alphahebe.control.recording import _evidence_digest, _validate_evidence_identity
from alphahebe.evidence import ExecutionCost, ExecutionEvidence


class JournalEvidenceCollector:
    """Cache completed evidence without replaying or rewriting an execution.

    The wrapped collector remains responsible for durable execution reservations.
    Missing/in-flight records are deliberately not retried automatically.
    """

    def __init__(self, collector, journal, repository, run_id, authority, access_token=None):
        self.collector, self.journal, self.repository = collector, journal, repository
        self.run_id, self.authority = run_id, authority
        self.evidence = {}
        self.access_token = access_token

    def collect(self, version, candidate_id, *, timeout_s=None):
        return self._collect(version, candidate_id, timeout_s=timeout_s)

    def collect_batch(self, version, candidate_id, *, batch, timeout_s=None):
        if self.authority != "search":
            raise ValueError("Batch selection is available only to search")
        return self._collect(version, candidate_id, batch=batch, timeout_s=timeout_s)

    def _collect(self, version, candidate_id, *, batch=None, timeout_s=None):
        deadline = Deadline(timeout_s)
        raw = self.journal.call(
            {
                "version": version.version_id,
                "digest": version.artifact_digest,
                "candidate_id": candidate_id,
                "authority": self.authority,
                **({"batch": asdict(batch)} if batch is not None else {}),
            },
            lambda: asdict(
                self.collector.collect(version, candidate_id, **deadline.kwargs())
                if batch is None
                else self.collector.collect_batch(
                    version, candidate_id, batch=batch, **deadline.kwargs()
                )
            ),
        )
        raw["cost"] = ExecutionCost(**raw["cost"])
        for key in ("rewards", "successes", "trajectory_refs"):
            raw[key] = tuple(raw[key])
        evidence = ExecutionEvidence(**raw)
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
        self.evidence[candidate_id] = evidence
        return evidence

    def _execution(self, candidate_id):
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
