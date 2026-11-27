"""Linked reruns persist their own complete evidence in the real SQLite repository."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from alphahebe import ArtifactPayload, ExecutionCost, ExecutionEvidence, RunRepository
from alphahebe.integrations.diana.runtime.replay import replay_execution
from alphahebe.runs import IntegrityError
from alphahebe.runs._storage.blobs import ContentAddressedBlobStore
from alphahebe.runs.history import RunHistory


@pytest.fixture(params=["search", "promotion"])
def original_execution(tmp_path, request):
    repository = RunRepository(tmp_path / "history", protected_access_token="fixture-secret")
    repository.create_run("run", {"fixture": True})
    attempt = repository.record_attempt(
        run_id="run", method_id="fixture", status="proposed", idempotency_key="attempt"
    )
    version = repository.commit_artifact(
        run_id="run",
        attempt_id=attempt.attempt_id,
        payload=ArtifactPayload(b"fixture", "prompt", "fixture", "text/plain", "v1", "text", "1"),
        idempotency_key="version",
    )
    original = repository.begin_execution(
        run_id="run",
        artifact_version_id=version.version_id,
        envelope={"identity": "fixed", "authority": request.param, "candidate_id": "candidate"},
        idempotency_key="original",
    )
    evidence = ExecutionEvidence(
        "candidate",
        "complete",
        artifact_digest=version.artifact_digest,
        evaluator_digest="fixed-evaluator",
        execution_digest="original-output",
        score=0.25,
        rewards=(0.0, 0.5),
        successes=(False, True),
        trajectory_refs=("dataset://sha256/" + "a" * 64, "trace://original"),
    )
    reference = repository.store_execution_evidence(original.execution_id, asdict(evidence))
    repository.finish_execution(
        original.execution_id,
        status="complete",
        evidence_ref=reference if request.param == "search" else None,
        protected_evidence_ref=reference if request.param == "promotion" else None,
        trajectory_refs=evidence.trajectory_refs,
    )
    return repository, version, repository.get_execution(original.execution_id)


def fresh_evidence(version, *, status="complete"):
    return ExecutionEvidence(
        "candidate",
        status,
        artifact_digest=version.artifact_digest,
        evaluator_digest="fixed-evaluator",
        execution_digest="fresh-replay-output",
        score=0.875 if status == "complete" else None,
        rewards=(0.75, 1.0) if status == "complete" else (),
        successes=(True, True) if status == "complete" else (),
        trajectory_refs=("dataset://sha256/" + "a" * 64, "trace://fresh-replay"),
        cost=ExecutionCost(model_calls=2, prompt_tokens=20, completion_tokens=9, wall_seconds=1.5),
        error="constructed executor failure" if status == "failed" else None,
    )


@pytest.mark.parametrize("status", ["complete", "failed"])
def test_linked_replay_evidence_resolves_after_reopening(original_execution, status):
    repository, version, original = original_execution
    authority = original.envelope["authority"]
    old_evidence = repository.load_execution_evidence(
        original.execution_id,
        access_token="fixture-secret" if authority == "promotion" else None,
    )
    evidence = fresh_evidence(version, status=status)
    calls = []

    def execute(payload, *, candidate_id):
        calls.append((payload, candidate_id))
        return evidence

    executor = SimpleNamespace(identity={"identity": "fixed"}, execute=execute)
    replay = replay_execution(repository, original.execution_id, executor, idempotency_key="replay")
    assert calls == [(repository.load_payload(version.version_id), "candidate")]
    assert replay.status == status and replay.execution_id != original.execution_id
    assert replay.replay_of_execution_id == original.execution_id
    assert replay.artifact_version_id == original.artifact_version_id
    assert replay.run_id == original.run_id and replay.envelope == original.envelope
    assert replay.trajectory_refs == evidence.trajectory_refs
    assert replay.cost == asdict(evidence.cost) and replay.error == evidence.error
    root = repository.root
    del repository

    reopened = RunRepository(root, protected_access_token="fixture-secret")
    assert reopened.get_execution(original.execution_id) == original
    if authority == "promotion":
        assert reopened.get_execution(replay.execution_id).protected_evidence_ref is None
        assert replay.evidence_ref is None
        assert not (root / "evidence").exists()
        assert (root / "protected").stat().st_mode & 0o777 == 0o700
        for token in (None, "wrong"):
            with pytest.raises(PermissionError):
                reopened.load_execution_evidence(replay.execution_id, access_token=token)
        token = "fixture-secret"
    else:
        assert replay.evidence_ref.startswith("evidence://sha256/")
        assert not (root / "protected").exists()
        token = None
    saved = reopened.load_execution_evidence(replay.execution_id, access_token=token)
    assert saved == json.loads(json.dumps(asdict(evidence)))
    assert (
        reopened.load_execution_evidence(original.execution_id, access_token=token) == old_evidence
    )
    measurements = RunHistory(reopened).measurements("run", access_token=token)
    assert [row["evidence_state"] for row in measurements] == ["available", "available"]
    assert [row["score"] for row in measurements] == [0.25, evidence.score]
    if status == "complete":
        assert [row["score"] for row in measurements[-1]["per_task"]] == [0.75, 1.0]
    else:
        assert measurements[-1]["per_task"] == []
    if authority == "promotion":
        assert all(
            row["evidence_state"] == "protected" for row in RunHistory(reopened).measurements("run")
        )
    with pytest.raises(ValueError, match="Replay key already exists"):
        replay_execution(reopened, original.execution_id, executor, idempotency_key="replay")
    assert len(calls) == 1 and len(reopened.list_executions("run")) == 2


def test_replay_storage_failure_is_terminal_without_missing_success_evidence(
    original_execution, monkeypatch
):
    repository, version, original = original_execution
    evidence = fresh_evidence(version)

    def unavailable(*_):
        raise OSError("constructed evidence storage failure")

    monkeypatch.setattr(ContentAddressedBlobStore, "write", unavailable)
    executor = SimpleNamespace(identity={"identity": "fixed"}, execute=lambda *_, **__: evidence)
    with pytest.raises(OSError, match="constructed evidence storage failure"):
        replay_execution(repository, original.execution_id, executor, idempotency_key="replay")
    reopened = RunRepository(repository.root, protected_access_token="fixture-secret")
    replay = reopened.list_executions("run")[-1]
    assert replay.status == "failed" and replay.error == "Replay failed (OSError)"
    assert replay.replay_of_execution_id == original.execution_id
    assert replay.evidence_ref is None and replay.protected_evidence_ref is None
    assert reopened.get_execution(original.execution_id) == original
    token = "fixture-secret" if original.envelope["authority"] == "promotion" else None
    with pytest.raises(IntegrityError, match="no supported persisted evidence"):
        reopened.load_execution_evidence(replay.execution_id, access_token=token)


def test_replay_failure_recording_does_not_replace_primary_failure(original_execution, monkeypatch):
    repository, _, original = original_execution
    primary = ValueError("constructed primary execution failure")

    def execute(*_, **__):
        raise primary

    def unavailable(*_, **__):
        raise OSError("constructed failure-recording failure")

    monkeypatch.setattr(repository, "finish_execution", unavailable)
    executor = SimpleNamespace(identity={"identity": "fixed"}, execute=execute)
    with pytest.raises(ValueError, match="constructed primary execution failure") as caught:
        replay_execution(repository, original.execution_id, executor, idempotency_key="replay")
    assert caught.value is primary
    assert isinstance(caught.value.__cause__, OSError)
    reopened = RunRepository(repository.root)
    assert reopened.get_execution(original.execution_id) == original
    assert reopened.list_executions("run")[-1].status == "pending"
