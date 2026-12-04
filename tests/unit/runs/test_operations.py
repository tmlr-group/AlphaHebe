from __future__ import annotations

import errno
import json
import multiprocessing
import os
import subprocess
import sys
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
from alphahebe.runs import operations


def _execution(repository: RunRepository, content: bytes = b"portable"):  # noqa: ANN202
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
            content,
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


@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_external_destination_created_after_validation_is_preserved(tmp_path, monkeypatch, kind):
    repository = RunRepository(tmp_path / "history")
    version, _ = _execution(repository)
    destination = tmp_path / "export"
    missing = tmp_path / "missing"
    write = operations._durable_write
    claimed = []

    def write_then_claim(path, content):
        write(path, content)
        if path.name == "manifest.json":
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    "import sys; from pathlib import Path; path = Path(sys.argv[1]); "
                    "{'directory': path.mkdir, 'file': lambda: path.write_bytes(b'other'), "
                    "'symlink': lambda: path.symlink_to(sys.argv[3])}[sys.argv[2]]()",
                    str(destination),
                    kind,
                    str(missing),
                ],
                check=True,
                timeout=10,
            )
            claimed.append(destination.lstat().st_ino)

    monkeypatch.setattr(operations, "_durable_write", write_then_claim)
    with pytest.raises(FileExistsError, match="must not already exist"):
        export_artifact(repository, version.version_id, destination)
    assert claimed == [destination.lstat().st_ino]
    if kind == "directory":
        assert list(destination.iterdir()) == []
    elif kind == "file":
        assert destination.read_bytes() == b"other"
    else:
        assert destination.readlink() == missing
        assert not missing.exists()
    assert list(tmp_path.glob(".export-*")) == []


def _publish_after_both_have_staged(root, version_id, destination, barrier):
    write = operations._durable_write

    def synchronized_write(path, content):
        write(path, content)
        if path.name == "manifest.json":
            barrier.wait(timeout=10)

    operations._durable_write = synchronized_write
    try:
        export_artifact(RunRepository(root), version_id, destination)
    except FileExistsError:
        raise SystemExit(17) from None


def test_two_processes_publish_at_most_one_complete_export(tmp_path):
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    destination = tmp_path / "export"
    writers = []
    for name in ("one", "two"):
        repository = RunRepository(tmp_path / name)
        version, _ = _execution(repository, name.encode())
        process = context.Process(
            target=_publish_after_both_have_staged,
            args=(repository.root, version.version_id, destination, barrier),
        )
        writers.append((process, version, name))

    repo_root = str(Path(__file__).resolve().parents[3])
    previous_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath_entries = [p for p in (previous_pythonpath or "").split(os.pathsep) if p]
    added_sys_path = False

    try:
        if repo_root not in sys.path:
            sys.path.append(repo_root)
            added_sys_path = True
        if repo_root not in pythonpath_entries:
            os.environ["PYTHONPATH"] = os.pathsep.join([*pythonpath_entries, repo_root])
        for process, _, _ in writers:
            process.start()
        for process, _, _ in writers:
            process.join(timeout=15)
        assert all(process.exitcode is not None for process, _, _ in writers)
        assert sorted(process.exitcode for process, _, _ in writers) == [0, 17]
        _, winner, name = next(writer for writer in writers if writer[0].exitcode == 0)
        assert (destination / "payload.bin").read_bytes() == name.encode()
        manifest = json.loads((destination / "manifest.json").read_text())
        assert manifest["version"]["artifact_digest"] == winner.artifact_digest
        assert list(tmp_path.glob(".export-*")) == []
    finally:
        for process, _, _ in writers:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        if added_sys_path and repo_root in sys.path:
            sys.path.remove(repo_root)
        if previous_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = previous_pythonpath


def test_export_without_exclusive_rename_fails_safely(tmp_path, monkeypatch):
    repository = RunRepository(tmp_path / "history")
    version, _ = _execution(repository)
    destination = tmp_path / "export"
    monkeypatch.setattr(operations.ctypes, "CDLL", lambda *_args, **_kwargs: object())

    with pytest.raises(OSError, match="does not support atomic exclusive") as error:
        export_artifact(repository, version.version_id, destination)
    assert error.value.errno == errno.ENOTSUP
    assert not destination.exists()
    assert list(tmp_path.glob(".export-*")) == []


@pytest.mark.parametrize("phase", ["staging", "parent"])
def test_export_sync_failure_preserves_publication_boundary(tmp_path, monkeypatch, phase):
    repository = RunRepository(tmp_path / "history")
    version, _ = _execution(repository)
    destination = tmp_path / "export"
    sync = operations._fsync_directory

    def fail_selected_sync(path):
        if (path == tmp_path) == (phase == "parent"):
            raise OSError(errno.EIO, "simulated directory sync failure")
        sync(path)

    monkeypatch.setattr(operations, "_fsync_directory", fail_selected_sync)
    with pytest.raises(OSError, match="simulated directory sync failure"):
        export_artifact(repository, version.version_id, destination)
    if phase == "staging":
        assert not destination.exists()
    else:
        assert (destination / "payload.bin").read_bytes() == b"portable"
        manifest = json.loads((destination / "manifest.json").read_text())
        assert manifest["version"]["artifact_digest"] == version.artifact_digest
    assert list(tmp_path.glob(".export-*")) == []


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
