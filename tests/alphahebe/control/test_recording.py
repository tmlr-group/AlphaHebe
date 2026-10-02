from __future__ import annotations

from pathlib import Path

import pytest

from alphahebe import ArtifactPayload, ExecutionCost, ExecutionEvidence, RunRepository
from alphahebe.control.recording import RepositoryEvidenceCollector


def _seed(repository: RunRepository):  # noqa: ANN202 - compact typed fixture
    repository.create_run("run-1", {"fixture": True})
    attempt = repository.record_attempt(
        run_id="run-1",
        method_id="seed",
        status="materialized",
        idempotency_key="seed-attempt",
    )
    return repository.commit_artifact(
        run_id="run-1",
        attempt_id=attempt.attempt_id,
        payload=ArtifactPayload(
            content=b"seed",
            artifact_kind="prompt",
            provider="fixture",
            media_type="text/plain",
            schema_version="fixture.v1",
            codec="utf8",
            codec_version="1",
        ),
        idempotency_key="seed-version",
    )


@pytest.mark.parametrize("malformation", ["candidate_id", "artifact_digest", "return_type"])
def test_malformed_collector_evidence_is_recorded_as_failed(
    tmp_path: Path,
    malformation: str,
) -> None:
    repository = RunRepository(tmp_path / "history")
    version = _seed(repository)

    class _Collector:
        @staticmethod
        def collect(_version, _candidate_id):  # noqa: ANN001, ANN205, ANN202
            if malformation == "return_type":
                return object()
            return ExecutionEvidence(
                candidate_id="other" if malformation == "candidate_id" else "candidate",
                status="complete",
                artifact_digest=(
                    "wrong" if malformation == "artifact_digest" else version.artifact_digest
                ),
                score=1.0,
            )

    collector = RepositoryEvidenceCollector(
        _Collector(),
        repository,
        run_id="run-1",
        authority="promotion",
        envelope={"fixture": True},
    )

    with pytest.raises((TypeError, ValueError)):
        collector.collect(version, "candidate")

    execution = repository.list_executions("run-1")[0]
    assert execution.status == "failed"
    assert execution.error is not None
    assert execution.protected_evidence_ref is None


@pytest.mark.parametrize("authority", ["search", "promotion"])
def test_evidence_survives_reopening_and_protected_evidence_requires_authority(tmp_path, authority):
    root = tmp_path / "history"
    repository = RunRepository(root, protected_access_token="fixture-secret")
    version = _seed(repository)
    evidence = ExecutionEvidence(
        "candidate",
        "complete",
        artifact_digest=version.artifact_digest,
        score=0.75,
        rewards=(0.5, 1.0),
        successes=(False, True),
        trajectory_refs=("trace://one",),
        cost=ExecutionCost(model_calls=2),
        evaluator_digest="golden-v1",
    )

    class Collector:
        def collect(self, version, candidate_id):
            return evidence

    collector = RepositoryEvidenceCollector(
        Collector(), repository, run_id="run-1", authority=authority, envelope={}
    )
    assert collector.collect(version, "candidate") == evidence
    execution_id = collector.execution_id_for("candidate")
    reopened = RunRepository(root, protected_access_token="fixture-secret")
    if authority == "promotion":
        assert reopened.get_execution(execution_id).protected_evidence_ref is None
        for token in (None, "wrong"):
            with pytest.raises(PermissionError):
                reopened.load_execution_evidence(execution_id, access_token=token)
        assert not (root / "evidence").exists()
    record = reopened.load_execution_evidence(
        execution_id, access_token="fixture-secret" if authority == "promotion" else None
    )
    assert record["score"] == 0.75
    assert record["rewards"] == [0.5, 1.0]
    assert record["successes"] == [False, True]
    assert record["cost"]["model_calls"] == 2
    assert record["evaluator_digest"] == "golden-v1"
