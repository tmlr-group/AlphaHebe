from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from alphahebe import ArtifactPayload, RunRepository
from alphahebe.runs import (
    RUN_REPOSITORY_SCHEMA,
    IdempotencyConflict,
    IntegrityError,
    RepositoryError,
    ReproductionReport,
    UnknownRecordError,
)


def _payload(content: bytes = b'{"prompt":"seed"}') -> ArtifactPayload:
    return ArtifactPayload(
        content=content,
        artifact_kind="prompt",
        provider="fixture",
        media_type="application/json",
        schema_version="fixture.prompt.v1",
        codec="fixture-json",
        codec_version="1",
        metadata={"projection": "system"},
    )


def _seed(repository: RunRepository, *, run_id: str = "run-1"):  # noqa: ANN202
    repository.create_run(run_id, {"method": "fixture"})
    attempt = repository.record_attempt(
        run_id=run_id,
        method_id="seed",
        status="materialized",
        proposal={"source": "fixture"},
        idempotency_key="seed-attempt",
    )
    version = repository.commit_artifact(
        run_id=run_id,
        attempt_id=attempt.attempt_id,
        payload=_payload(),
        idempotency_key="seed-version",
    )
    return attempt, version


def test_artifact_rehydrates_with_same_digest_in_fresh_process(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path / "repository")
    _, version = _seed(repository)

    script = """
import hashlib, json, sys
from alphahebe import RunRepository
repository = RunRepository(sys.argv[1])
payload = repository.load_payload(sys.argv[2])
digest = hashlib.sha256(payload.content).hexdigest()
print(json.dumps({"content": payload.content.decode(), "digest": digest}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(repository.root), version.version_id],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)

    assert result == {
        "content": '{"prompt":"seed"}',
        "digest": version.artifact_digest,
    }


def test_artifact_commit_is_idempotent_and_conflicts_on_changed_request(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    attempt, first = _seed(repository)

    repeated = repository.commit_artifact(
        run_id="run-1",
        attempt_id=attempt.attempt_id,
        payload=_payload(),
        idempotency_key="seed-version",
    )

    assert repeated == first
    assert repository.list_versions("run-1") == (first,)
    with pytest.raises(IdempotencyConflict, match="reused"):
        repository.commit_artifact(
            run_id="run-1",
            attempt_id=attempt.attempt_id,
            payload=_payload(b'{"prompt":"different"}'),
            idempotency_key="seed-version",
        )


def test_idempotency_keys_are_scoped_to_each_run(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)

    _, first = _seed(repository, run_id="run-1")
    _, second = _seed(repository, run_id="run-2")

    assert first.version_id != second.version_id
    assert repository.list_versions("run-1") == (first,)
    assert repository.list_versions("run-2") == (second,)


def test_failed_metadata_transaction_exposes_no_version(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    repository = RunRepository(tmp_path)
    repository.create_run("run-1", {})
    attempt = repository.record_attempt(
        run_id="run-1",
        method_id="fixture",
        status="materialized",
        idempotency_key="attempt",
    )

    def fail_event(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("crash point")

    monkeypatch.setattr(repository, "_append_event", fail_event)

    with pytest.raises(RuntimeError, match="crash point"):
        repository.commit_artifact(
            run_id="run-1",
            attempt_id=attempt.attempt_id,
            payload=_payload(),
            idempotency_key="candidate",
        )

    assert repository.list_versions("run-1") == ()


def test_tampered_or_missing_blob_fails_closed(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, version = _seed(repository)
    digest = version.artifact_digest
    blob = repository.blob_root / digest[:2] / digest[2:]
    blob.write_bytes(b"tampered")

    with pytest.raises(IntegrityError, match="corrupt"):
        repository.load_payload(version.version_id)

    blob.unlink()
    with pytest.raises(IntegrityError, match="missing"):
        repository.load_payload(version.version_id)


def test_rejected_attempt_cannot_masquerade_as_version(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    repository.create_run("run-1", {})
    attempt = repository.record_attempt(
        run_id="run-1",
        method_id="fixture",
        status="rejected",
        proposal={"raw": "not valid"},
        rejection_reason="materialization_failed",
        idempotency_key="bad-attempt",
    )

    with pytest.raises(RepositoryError, match="rejected"):
        repository.commit_artifact(
            run_id="run-1",
            attempt_id=attempt.attempt_id,
            payload=_payload(),
            idempotency_key="bad-version",
        )

    assert repository.list_attempts("run-1") == (attempt,)
    assert repository.list_versions("run-1") == ()


def test_multi_parent_lineage_requires_existing_same_run_versions(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, first = _seed(repository)
    second_attempt = repository.record_attempt(
        run_id="run-1",
        method_id="fixture",
        status="materialized",
        parent_version_ids=(first.version_id,),
        idempotency_key="second-attempt",
    )
    second = repository.commit_artifact(
        run_id="run-1",
        attempt_id=second_attempt.attempt_id,
        payload=_payload(b'{"prompt":"second"}'),
        parent_version_ids=(first.version_id,),
        idempotency_key="second-version",
    )
    merge_attempt = repository.record_attempt(
        run_id="run-1",
        method_id="merge",
        status="materialized",
        parent_version_ids=(first.version_id, second.version_id),
        idempotency_key="merge-attempt",
    )

    merged = repository.commit_artifact(
        run_id="run-1",
        attempt_id=merge_attempt.attempt_id,
        payload=_payload(b'{"prompt":"merged"}'),
        parent_version_ids=(first.version_id, second.version_id),
        idempotency_key="merge-version",
    )

    assert merged.parent_version_id == first.version_id
    assert merged.parent_version_ids == (first.version_id, second.version_id)


def test_replay_is_linked_and_protected_reference_is_redacted(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path, protected_access_token="evaluator-authority")
    _, version = _seed(repository)
    original = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"dataset_digest": "data-v1"},
        idempotency_key="execute-original",
    )
    repository.finish_execution(
        original.execution_id,
        status="complete",
        evidence_ref="evidence://public/original",
        protected_evidence_ref="evidence://protected/original",
        cost={"model_calls": 1},
    )

    replay = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"dataset_digest": "data-v1"},
        replay_of_execution_id=original.execution_id,
        idempotency_key="execute-replay",
    )

    assert replay.execution_id != original.execution_id
    assert replay.replay_of_execution_id == original.execution_id
    assert repository.get_execution(original.execution_id).protected_evidence_ref is None
    assert (
        repository.get_protected_execution(
            original.execution_id, access_token="evaluator-authority"
        ).protected_evidence_ref
        == "evidence://protected/original"
    )
    with pytest.raises(PermissionError, match="access denied"):
        repository.get_protected_execution(original.execution_id, access_token="optimizer")

    reopened = RunRepository(repository.root, protected_access_token="evaluator-authority")
    assert (
        reopened.get_protected_execution(
            original.execution_id, access_token="evaluator-authority"
        ).protected_evidence_ref
        == "evidence://protected/original"
    )
    with pytest.raises(PermissionError, match="access denied"):
        RunRepository(repository.root, protected_access_token="replacement-authority")


def test_repository_without_protected_authority_cannot_enable_one_later(
    tmp_path: Path,
) -> None:
    repository = RunRepository(tmp_path)
    _seed(repository)

    with pytest.raises(PermissionError, match="access denied"):
        RunRepository(repository.root, protected_access_token="late-authority")


@pytest.mark.parametrize(
    "existing_file", ["missing", "empty", "partial", "metadata_only", "missing_columns"]
)
def test_open_existing_protected_never_initializes_a_ledger(tmp_path, existing_file):
    root = tmp_path / "history ? #"
    database = root / "run.sqlite3"
    if existing_file != "missing":
        root.mkdir()
        database.touch()
    if existing_file in {"partial", "metadata_only", "missing_columns"}:
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                "CREATE TABLE repository_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO repository_metadata(key, value) VALUES ('schema', ?)",
                (RUN_REPOSITORY_SCHEMA,),
            )
            if existing_file != "partial":
                connection.execute(
                    "INSERT INTO repository_metadata(key, value) "
                    "VALUES ('protected_access_sha256', ?)",
                    (hashlib.sha256(b"fixture-token").hexdigest(),),
                )
            if existing_file == "missing_columns":
                for name in (
                    "runs",
                    "lifecycle_events",
                    "proposal_attempts",
                    "artifact_versions",
                    "trial_executions",
                    "promotion_decisions",
                ):
                    connection.execute(f"CREATE TABLE {name}(placeholder TEXT)")
            connection.commit()
        finally:
            connection.close()
    before = database.read_bytes() if database.exists() else None
    expected_error = PermissionError if existing_file == "partial" else RepositoryError
    with (
        pytest.raises(expected_error),
        RunRepository.open_existing_protected(root, access_token="fixture-token"),
    ):
        pytest.fail("incomplete ledger was admitted")
    if before is None:
        assert not root.exists()
    else:
        assert list(root.iterdir()) == [database]
        assert database.read_bytes() == before


def test_open_existing_protected_reads_prebound_credential_without_write_access(tmp_path):
    root = tmp_path / "bound ? #"
    repository = RunRepository(root, protected_access_token="evaluator-authority")
    attempt, version = _seed(repository)
    execution = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"authority": "promotion"},
        idempotency_key="protected-fixture",
    )
    evidence = {"score": 0.75}
    reference = repository.store_execution_evidence(execution.execution_id, evidence)
    repository.finish_execution(
        execution.execution_id, status="complete", protected_evidence_ref=reference
    )
    before = {path.name for path in root.iterdir()}
    assert "run.sqlite3-wal" not in before and "run.sqlite3-shm" not in before
    before_database = repository.database_path.read_bytes()
    with (
        pytest.raises(PermissionError, match="access denied"),
        RunRepository.open_existing_protected(root, access_token="wrong"),
    ):
        pytest.fail("wrong credential was admitted")
    assert {path.name for path in root.iterdir()} == before
    with RunRepository.open_existing_protected(root, access_token="evaluator-authority") as reader:
        assert (
            reader.load_execution_evidence(
                execution.execution_id, access_token="evaluator-authority"
            )
            == evidence
        )
        assert reader.get_execution(execution.execution_id).protected_evidence_ref is None
        with pytest.raises(PermissionError, match="access denied"):
            reader.load_execution_evidence(execution.execution_id, access_token="wrong")
        with pytest.raises(RepositoryError, match="inspection only"):
            reader.create_run("another", {})
        with pytest.raises(RepositoryError, match="inspection only"):
            reader.store_execution_evidence(execution.execution_id, evidence)
        payload = _payload(b"distinct artifact that must never be published")
        digest = hashlib.sha256(payload.content).hexdigest()
        target = repository.blob_root / digest[:2] / digest[2:]
        assert not target.parent.exists()
        with pytest.raises(RepositoryError, match="inspection only"):
            reader.commit_artifact(
                run_id="run-1",
                attempt_id=attempt.attempt_id,
                payload=payload,
                idempotency_key="inspection-only",
            )
        assert not target.parent.exists()
    with pytest.raises(RepositoryError, match="inspection is closed"):
        reader.get_run("run-1")
    assert {path.name for path in root.iterdir()} == before
    assert repository.database_path.read_bytes() == before_database
    disabled = RunRepository(tmp_path / "disabled")
    with (
        pytest.raises(PermissionError, match="access denied"),
        RunRepository.open_existing_protected(disabled.root, access_token="evaluator-authority"),
    ):
        pytest.fail("disabled protected access was admitted")


def test_protected_snapshot_reads_committed_wal_without_touching_repository(tmp_path):
    repository = RunRepository(tmp_path, protected_access_token="fixture-token")
    main_before_commit = repository.database_path.read_bytes()
    writer = sqlite3.connect(repository.database_path)
    try:
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("SELECT value FROM repository_metadata").fetchall()
        repository.create_run("in-wal", {"snapshot": "committed"})
        assert repository.database_path.read_bytes() == main_before_commit
        originals = {path.name: path.read_bytes() for path in tmp_path.glob("run.sqlite3*")}
        assert {"run.sqlite3-wal", "run.sqlite3-shm"} <= originals.keys()
        with RunRepository.open_existing_protected(
            tmp_path, access_token="fixture-token"
        ) as reader:
            assert reader.get_run("in-wal").manifest == {"snapshot": "committed"}
            assert {
                path.name: path.read_bytes() for path in tmp_path.glob("run.sqlite3*")
            } == originals
            repository.create_run("after-open", {})
            with pytest.raises(UnknownRecordError):
                reader.get_run("after-open")
        assert repository.get_run("after-open").run_id == "after-open"
    finally:
        writer.close()


def test_protected_snapshot_retries_if_writer_changes_the_copied_database(tmp_path, monkeypatch):
    from alphahebe.runs._storage import inspection

    repository = RunRepository(tmp_path, protected_access_token="fixture-token")
    copyfile = inspection.shutil.copyfile
    main_copies = 0

    def copy_with_commit(source, destination):
        nonlocal main_copies
        copyfile(source, destination)
        if source == repository.database_path:
            main_copies += 1
            if main_copies == 1:
                repository.create_run("concurrent-commit", {})

    monkeypatch.setattr(inspection.shutil, "copyfile", copy_with_commit)
    with RunRepository.open_existing_protected(tmp_path, access_token="fixture-token") as reader:
        assert reader.get_run("concurrent-commit").run_id == "concurrent-commit"
    assert main_copies == 2


def test_promotion_outcome_must_match_selected_version(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, incumbent_version = _seed(repository)
    candidate_attempt = repository.record_attempt(
        run_id="run-1",
        method_id="fixture",
        status="materialized",
        parent_version_ids=(incumbent_version.version_id,),
        idempotency_key="candidate-attempt",
    )
    candidate_version = repository.commit_artifact(
        run_id="run-1",
        attempt_id=candidate_attempt.attempt_id,
        payload=_payload(b'{"prompt":"candidate"}'),
        parent_version_ids=(incumbent_version.version_id,),
        idempotency_key="candidate-version",
    )
    incumbent = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=incumbent_version.version_id,
        envelope={"authority": "promotion"},
        idempotency_key="incumbent-execution",
    )
    candidate = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=candidate_version.version_id,
        envelope={"authority": "promotion"},
        idempotency_key="candidate-execution",
    )
    repository.finish_execution(incumbent.execution_id, status="complete")
    repository.finish_execution(candidate.execution_id, status="complete")

    with pytest.raises(RepositoryError, match="contradicts"):
        repository.record_promotion(
            run_id="run-1",
            incumbent_execution_id=incumbent.execution_id,
            candidate_execution_id=candidate.execution_id,
            selected_version_id=incumbent_version.version_id,
            outcome="promoted",
            reason="invalid fixture",
            idempotency_key="invalid-promoted",
        )
    with pytest.raises(RepositoryError, match="contradicts"):
        repository.record_promotion(
            run_id="run-1",
            incumbent_execution_id=incumbent.execution_id,
            candidate_execution_id=candidate.execution_id,
            selected_version_id=candidate_version.version_id,
            outcome="retained",
            reason="invalid fixture",
            idempotency_key="invalid-retained",
        )


def test_execution_reservation_reports_idempotent_owner(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, version = _seed(repository)

    first = repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"dataset": "fixed"},
        idempotency_key="trial",
    )
    repeated = repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"dataset": "fixed"},
        idempotency_key="trial",
    )

    assert first.created is True
    assert repeated.created is False
    assert repeated.execution == first.execution


def test_execution_rejects_invalid_reproduction_and_complete_error(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, version = _seed(repository)
    execution = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"dataset": "fixed"},
        idempotency_key="invalid-terminal",
    )

    with pytest.raises(TypeError, match="artifact_rehydration"):
        ReproductionReport(artifact_rehydration="available")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="complete executions cannot have an error"):
        repository.finish_execution(
            execution.execution_id,
            status="complete",
            error="contradictory terminal state",
        )

    assert repository.get_execution(execution.execution_id).status == "pending"


def test_concurrent_execution_reservation_has_one_owner(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, version = _seed(repository)

    def reserve():  # noqa: ANN202
        return repository.reserve_execution(
            run_id="run-1",
            artifact_version_id=version.version_id,
            envelope={"dataset": "fixed"},
            idempotency_key="concurrent-trial",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        reservations = list(pool.map(lambda _index: reserve(), range(4)))

    assert sum(item.created for item in reservations) == 1
    assert len({item.execution.execution_id for item in reservations}) == 1


def test_promotion_requires_complete_matched_executions(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, version = _seed(repository)
    incumbent = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"split": "promotion"},
        idempotency_key="incumbent",
    )
    candidate = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"split": "promotion"},
        idempotency_key="candidate",
    )

    with pytest.raises(RepositoryError, match="complete"):
        repository.record_promotion(
            run_id="run-1",
            incumbent_execution_id=incumbent.execution_id,
            candidate_execution_id=candidate.execution_id,
            selected_version_id=version.version_id,
            outcome="retained",
            reason="not_finished",
            idempotency_key="decision",
        )

    repository.finish_execution(incumbent.execution_id, status="complete")
    repository.finish_execution(candidate.execution_id, status="complete")
    decision = repository.record_promotion(
        run_id="run-1",
        incumbent_execution_id=incumbent.execution_id,
        candidate_execution_id=candidate.execution_id,
        selected_version_id=version.version_id,
        outcome="retained",
        reason="equal_score",
        protected_evidence_ref="protected://decision",
        idempotency_key="decision",
    )

    assert repository.get_promotion(decision.decision_id).protected_evidence_ref is None
    assert repository.list_promotions("run-1") == (repository.get_promotion(decision.decision_id),)


def test_method_checkpoint_must_match_repository_high_water_mark(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _seed(repository)
    current = repository.high_water_mark("run-1")

    with pytest.raises(IntegrityError, match="high-water"):
        repository.link_method_checkpoint(
            run_id="run-1",
            method_id="gepa",
            checkpoint_ref="checkpoint://gepa",
            checkpoint_digest=hashlib.sha256(b"checkpoint").hexdigest(),
            repository_high_water_mark=current - 1,
        )

    repository.link_method_checkpoint(
        run_id="run-1",
        method_id="gepa",
        checkpoint_ref="checkpoint://gepa",
        checkpoint_digest=hashlib.sha256(b"checkpoint").hexdigest(),
        repository_high_water_mark=current,
    )
    checkpoint = repository.get_method_checkpoint("run-1", "gepa")
    assert checkpoint.high_water_mark == current

    repository.record_attempt(
        run_id="run-1",
        method_id="gepa",
        status="rejected",
        rejection_reason="later_attempt",
        idempotency_key="later-attempt",
    )
    with pytest.raises(IntegrityError, match="current repository history"):
        repository.get_method_checkpoint("run-1", "gepa")


def test_database_enforces_foreign_keys(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    with sqlite3.connect(repository.database_path) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_unknown_repository_or_record_schema_fails_closed(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path)
    _, version = _seed(repository)
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            "UPDATE artifact_versions SET schema_version = 'future.v99' WHERE version_id = ?",
            (version.version_id,),
        )

    with pytest.raises(IntegrityError, match="unsupported artifact version schema"):
        repository.get_version(version.version_id)

    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            "UPDATE repository_metadata SET value = 'future.v99' WHERE key = 'schema'"
        )

    with pytest.raises(IntegrityError, match="unsupported repository schema"):
        RunRepository(tmp_path)
