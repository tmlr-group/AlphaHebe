from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphahebe import (
    ArtifactPayload,
    ReproductionReport,
    ReproductionStatus,
    RunRepository,
    export_artifact,
    inspect_run,
    prepare_replay,
)


def _execution(repository: RunRepository):  # noqa: ANN202
    repository.create_run("run-1", {"method": "fixture"})
    attempt = repository.record_attempt(
        run_id="run-1",
        method_id="seed",
        status="materialized",
        idempotency_key="attempt",
    )
    version = repository.commit_artifact(
        run_id="run-1",
        attempt_id=attempt.attempt_id,
        payload=ArtifactPayload(
            b"portable",
            "prompt",
            "fixture",
            "text/plain",
            "fixture.v1",
            "utf8",
            "1",
        ),
        idempotency_key="version",
    )
    execution = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={"model": "fixture-v1", "seed": 7},
        idempotency_key="execution",
    )
    execution = repository.finish_execution(
        execution.execution_id,
        status="complete",
        evidence_ref="public://score",
        protected_evidence_ref="protected://score",
        reproduction=ReproductionReport(
            artifact_rehydration=ReproductionStatus("available"),
            execution_rerun=ReproductionStatus("available"),
            runtime_resume=ReproductionStatus("blocked", "runtime has no checkpoint API"),
            numeric_equivalence=ReproductionStatus("unknown", "external model is nondeterministic"),
        ),
    )
    return version, execution


def test_inspection_is_complete_and_redacts_protected_references(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path / "history")
    version, execution = _execution(repository)

    inventory = inspect_run(repository, "run-1")

    assert inventory["versions"][0]["version_id"] == version.version_id
    assert inventory["executions"][0]["execution_id"] == execution.execution_id
    assert inventory["executions"][0]["protected_evidence_ref"] is None
    assert inventory["executions"][0]["reproduction"]["runtime_resume"] == {
        "state": "blocked",
        "detail": "runtime has no checkpoint API",
    }


def test_export_is_portable_and_does_not_overwrite(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path / "history")
    version, _ = _execution(repository)
    destination = tmp_path / "export"

    export_artifact(repository, version.version_id, destination)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))

    assert (destination / "payload.bin").read_bytes() == b"portable"
    assert manifest["version"]["artifact_digest"] == version.artifact_digest
    assert manifest["payload"]["codec"] == "utf8"
    try:
        export_artifact(repository, version.version_id, destination)
    except FileExistsError:
        pass
    else:
        raise AssertionError("export must not overwrite an existing destination")


def test_export_rejects_existing_dangling_destination_link(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path / "history")
    version, _ = _execution(repository)
    missing = tmp_path / "missing"
    destination = tmp_path / "export"
    destination.symlink_to(missing, target_is_directory=True)

    with pytest.raises(FileExistsError, match="must not already exist"):
        export_artifact(repository, version.version_id, destination)

    assert destination.readlink() == missing
    assert not missing.exists()


def test_export_keeps_the_resolved_parent_directory(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path / "history")
    version, _ = _execution(repository)
    parent = tmp_path / "real"
    parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)

    expected = (parent / "export").resolve()
    assert export_artifact(repository, version.version_id, alias / "export") == expected


def test_prepare_replay_creates_linked_pending_execution(tmp_path: Path) -> None:
    repository = RunRepository(tmp_path / "history")
    _, original = _execution(repository)

    replay = prepare_replay(
        RunRepository(repository.root),
        original.execution_id,
        idempotency_key="replay-1",
    )

    assert replay.execution_id != original.execution_id
    assert replay.replay_of_execution_id == original.execution_id
    assert replay.artifact_version_id == original.artifact_version_id
    assert replay.envelope == original.envelope
    assert repository.get_execution(original.execution_id).status == "complete"
