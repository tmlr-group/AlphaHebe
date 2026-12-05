"""Linked replay history must not replace original optimization dispatches."""

import json

import pytest

from alphahebe import ExecutionEvidence, RunRepository
from alphahebe._internal.json_file import digest, write_json
from alphahebe.optimization.evidence import ExecutionCost
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.runs.search_journal import SearchJournal
from tests.unit.control.test_recording import _seed


@pytest.mark.parametrize("authority", ["search", "promotion"])
@pytest.mark.parametrize("replay_status", ["pending", "complete", "failed"])
def test_resume_reuses_original_evidence_after_linked_replay(tmp_path, authority, replay_status):
    repository = RunRepository(tmp_path / "history", protected_access_token="fixture-access")
    version = _seed(repository)
    calls = []

    class Collector:
        def collect(self, version, candidate_id):
            calls.append(candidate_id)
            return ExecutionEvidence(
                candidate_id, "complete", artifact_digest=version.artifact_digest, score=1
            )

    recorded = RepositoryEvidenceCollector(
        Collector(), repository, run_id="run-1", authority=authority, envelope={"fixture": True}
    )
    path = tmp_path / "calls.json"

    def collector(resume=False):
        return JournalEvidenceCollector(
            recorded,
            SearchJournal(path, {}, resume=resume),
            repository,
            "run-1",
            authority,
            access_token="fixture-access" if authority == "promotion" else None,
        )

    first = collector()
    expected = first.collect(version, "candidate")
    original_id = first.execution_id_for("candidate")
    original = repository.get_execution(original_id)
    saved = path.read_bytes()
    replay = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope=original.envelope,
        replay_of_execution_id=original_id,
        idempotency_key="replay",
    )
    if replay_status != "pending":
        repository.finish_execution(
            replay.execution_id,
            status=replay_status,
            error="fixture replay failed" if replay_status == "failed" else None,
        )
    resumed = collector(True)
    assert resumed.collect(version, "candidate") == expected
    assert resumed.execution_id_for("candidate") == original_id
    assert calls == ["candidate"]
    assert path.read_bytes() == saved
    assert repository.get_execution(replay.execution_id).status == replay_status

    # Filtering replays must not hide two genuinely competing original dispatches.
    repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope=original.envelope,
        idempotency_key="duplicate-original",
    )
    with pytest.raises(ValueError, match="exactly one recorded execution"):
        collector(True).collect(version, "candidate")


def _interrupted_receipt(tmp_path, monkeypatch, authority="search", *, batch=None, failed=False):
    repository = RunRepository(tmp_path / "history", protected_access_token="fixture-access")
    version = _seed(repository)
    calls = []

    class Collector:
        def collect(self, version, candidate_id):
            calls.append(candidate_id)
            return ExecutionEvidence(
                candidate_id,
                "failed" if failed else "complete",
                artifact_digest=version.artifact_digest,
                score=None if failed else 0.5,
                rewards=() if failed else (0.5,),
                successes=() if failed else (True,),
                trajectory_refs=("fixture://authorized-training-evidence",),
                cost=ExecutionCost(prompt_tokens=3, model_calls=1),
                error="fixture provider failed" if failed else None,
            )

        def collect_batch(self, version, candidate_id, *, batch):
            assert batch is not None
            return self.collect(version, candidate_id)

    recorded = RepositoryEvidenceCollector(
        Collector(), repository, run_id="run-1", authority=authority, envelope={"fixture": True}
    )
    path = tmp_path / "calls.json"

    def collector(resume=False, *, token="fixture-access"):
        return JournalEvidenceCollector(
            recorded,
            SearchJournal(path, {"run": "fixture"}, resume=resume),
            repository,
            "run-1",
            authority,
            access_token=token if authority == "promotion" else None,
        )

    first = collector()

    def interrupted_save(*_):
        raise ConnectionError("lost caller before journal result commit")

    monkeypatch.setattr(first.journal, "_complete_call", interrupted_save)
    with pytest.raises(ConnectionError):
        if batch is None:
            first.collect(version, "candidate")
        else:
            first.collect_batch(version, "candidate", batch=batch)
    assert first.journal.state["calls"][0]["status"] == "pending"
    return repository, version, calls, collector


@pytest.mark.parametrize("authority", ["search", "promotion"])
def test_receipt_recovers_completed_evidence_before_outer_journal_commit(
    tmp_path, monkeypatch, authority
):
    repository, version, calls, collector = _interrupted_receipt(tmp_path, monkeypatch, authority)
    resumed = collector(True)
    executions = repository.list_executions("run-1")
    saved = resumed.journal.path.read_bytes()
    evidence = resumed.reconcile(version, "candidate", consume=False)
    assert evidence.status == "complete"
    assert evidence.score == 0.5
    assert evidence.rewards == (0.5,)
    assert evidence.cost == ExecutionCost(prompt_tokens=3, model_calls=1)
    assert resumed.journal.cursor == 0
    assert resumed.journal.path.read_bytes() == saved
    assert resumed.reconcile(version, "candidate") == evidence
    assert resumed.journal.cursor == 1
    assert resumed.journal.state["calls"][0]["status"] == "complete"
    resumed.journal.finish()
    assert collector(True).collect(version, "candidate") == evidence
    assert calls == ["candidate"]
    assert repository.list_executions("run-1") == executions


def test_collect_can_recover_matching_batch_receipt_without_executing_again(tmp_path, monkeypatch):
    batch = SearchBatch("train", ("task-1",))
    repository, version, calls, collector = _interrupted_receipt(tmp_path, monkeypatch, batch=batch)
    resumed = collector(True)
    with pytest.raises(ValueError, match="recorded identity"):
        resumed.reconcile(version, "candidate", batch=SearchBatch("train", ("task-2",)))
    evidence = resumed.collect_batch(version, "candidate", batch=batch)
    assert evidence.status == "complete"
    assert calls == ["candidate"]
    assert len(repository.list_executions("run-1")) == 1


def test_pending_execution_without_receipt_cannot_be_scored_or_dispatched(tmp_path, monkeypatch):
    _, version, calls, collector = _interrupted_receipt(tmp_path, monkeypatch)
    receipt = next(tmp_path.glob("calls-receipts/*.json"))
    receipt.unlink()
    resumed = collector(True)
    saved = resumed.journal.path.read_bytes()
    assert resumed.reconcile(version, "candidate") is None
    with pytest.raises(RuntimeError, match="unresolved; refusing"):
        resumed.collect(version, "candidate")
    assert calls == ["candidate"]
    assert resumed.journal.path.read_bytes() == saved


def test_failed_receipt_does_not_become_successful_pending_recovery(tmp_path, monkeypatch):
    _, version, calls, collector = _interrupted_receipt(tmp_path, monkeypatch, failed=True)
    resumed = collector(True)
    saved = resumed.journal.path.read_bytes()
    assert resumed.reconcile(version, "candidate") is None
    with pytest.raises(RuntimeError, match="unresolved; refusing"):
        resumed.collect(version, "candidate")
    assert calls == ["candidate"]
    assert resumed.journal.path.read_bytes() == saved


@pytest.mark.parametrize("tamper", ["digest", "owner", "candidate", "score"])
def test_receipt_integrity_and_execution_identity_are_checked_before_pending_commit(
    tmp_path, monkeypatch, tamper
):
    _, version, calls, collector = _interrupted_receipt(tmp_path, monkeypatch)
    receipt = next(tmp_path.glob("calls-receipts/*.json"))
    saved = json.loads(receipt.read_text())
    if tamper == "digest":
        saved["digest"] = "bad"
    else:
        if tamper == "owner":
            saved["state"]["owner"]["run_id"] = "another-run"
        elif tamper == "candidate":
            saved["state"]["result"]["candidate_id"] = "another-candidate"
        else:
            saved["state"]["result"]["score"] = 1
        saved["digest"] = digest(saved["state"])
    write_json(receipt, saved)
    resumed = collector(True)
    journal_bytes = resumed.journal.path.read_bytes()
    with pytest.raises(ValueError):
        resumed.reconcile(version, "candidate")
    assert resumed.journal.cursor == 0
    assert resumed.journal.path.read_bytes() == journal_bytes
    assert calls == ["candidate"]


def test_promotion_receipt_requires_protected_execution_access(tmp_path, monkeypatch):
    _, version, calls, collector = _interrupted_receipt(tmp_path, monkeypatch, "promotion")
    resumed = collector(True, token="wrong-token")
    saved = resumed.journal.path.read_bytes()
    with pytest.raises(PermissionError):
        resumed.reconcile(version, "candidate")
    assert resumed.journal.cursor == 0
    assert resumed.journal.path.read_bytes() == saved
    assert calls == ["candidate"]


def test_explicit_linked_recovery_reconciles_failed_original_without_redispatch(tmp_path):
    from dataclasses import asdict

    repository = RunRepository(tmp_path / "history")
    version = _seed(repository)
    original = repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"authority": "search", "candidate_id": "candidate"},
        idempotency_key="original",
    ).execution
    repository.finish_execution(original.execution_id, status="failed", error="partial block")
    linked = repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"authority": "search", "candidate_id": "candidate"},
        idempotency_key="recovery-v1",
        replay_of_execution_id=original.execution_id,
    ).execution
    evidence = ExecutionEvidence(
        "candidate", "complete", artifact_digest=version.artifact_digest, score=1
    )
    ref = repository.store_execution_evidence(linked.execution_id, asdict(evidence))
    repository.finish_execution(linked.execution_id, status="complete", evidence_ref=ref)
    path = tmp_path / "calls.json"
    journal = SearchJournal(path, {"fixture": True})
    request = {
        "version": version.version_id,
        "digest": version.artifact_digest,
        "candidate_id": "candidate",
        "authority": "search",
    }
    with pytest.raises(RuntimeError, match="interrupted"):
        journal.call(request, lambda: (_ for _ in ()).throw(RuntimeError("interrupted")))
    journal = SearchJournal(path, {"fixture": True}, resume=True)
    collector = JournalEvidenceCollector(
        None,
        journal,
        repository,
        "run-1",
        "search",
        linked_recovery={
            "candidate_id": "candidate",
            "original_execution_id": original.execution_id,
            "linked_execution_id": linked.execution_id,
        },
    )
    state = {
        "schema": "alphahebe.execution-receipt.v1",
        "owner": collector._receipt_owner(),
        "request": request,
        "result": asdict(evidence),
    }
    write_json(collector._receipt_path(request), {"state": state, "digest": digest(state)})
    assert collector.collect(version, "candidate") == evidence
    assert collector.execution_id_for("candidate") == linked.execution_id
    assert repository.get_execution(original.execution_id).status == "failed"
    bad = dict(collector.linked_recovery, original_execution_id=linked.execution_id)
    collector.linked_recovery = bad
    with pytest.raises(ValueError, match="does not match"):
        collector.execution_id_for("candidate")


def test_linked_recovery_rejects_competing_originals(tmp_path):
    repository = RunRepository(tmp_path / "history")
    version = _seed(repository)
    envelope = {"authority": "search", "candidate_id": "candidate"}
    original = repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope=envelope,
        idempotency_key="original",
    ).execution
    repository.finish_execution(original.execution_id, status="failed", error="failed")
    linked = repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope=envelope,
        idempotency_key="linked",
        replay_of_execution_id=original.execution_id,
    ).execution
    repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope=envelope,
        idempotency_key="competing",
    )
    collector = JournalEvidenceCollector(
        None,
        SearchJournal(tmp_path / "calls.json", {}),
        repository,
        "run-1",
        "search",
        linked_recovery={
            "candidate_id": "candidate",
            "original_execution_id": original.execution_id,
            "linked_execution_id": linked.execution_id,
        },
    )
    with pytest.raises(ValueError, match="does not match"):
        collector.execution_id_for("candidate")


@pytest.mark.parametrize("authority", ["search", "promotion"])
def test_opt_in_failed_search_receipt_advances_without_dispatch_or_score(
    tmp_path, monkeypatch, authority
):
    repository, version, calls, collector = _interrupted_receipt(
        tmp_path, monkeypatch, authority, failed=True
    )
    resumed = collector(True)
    resumed.reconcile_failed_search = True
    if authority == "promotion":
        assert resumed.reconcile(version, "candidate") is None
        assert resumed.journal.cursor == 0
    else:
        evidence = resumed.reconcile(version, "candidate")
        assert evidence.status == "failed" and evidence.score is None
        assert evidence.cost.model_calls == 1
        assert resumed.journal.cursor == 1
        assert repository.get_execution(resumed.execution_id_for("candidate")).status == "failed"
    assert calls == ["candidate"]
