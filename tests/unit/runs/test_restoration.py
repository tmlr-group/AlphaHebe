"""Historical exports and switches use retained bytes, never old scores."""

from __future__ import annotations

import base64
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from alphahebe.artifacts import ArtifactPayload
from alphahebe.runs.repository import (
    IdempotencyConflict,
    IntegrityError,
    RepositoryError,
    RunRepository,
)
from alphahebe.runs.restoration import (
    MaterializedFile,
    fork_version,
    materialize_version,
    payload_files,
    restore_version,
)


def source_payload(text="print(1)\n", *, name="agent.py", mode="100755"):
    return ArtifactPayload(
        json.dumps(
            {
                "revision": "a" * 40,
                "files": {name: base64.b64encode(text.encode()).decode()},
                "modes": {name: mode},
            }
        ).encode(),
        "source",
        "git",
        "application/vnd.alphahebe.source-tree+json",
        "alphahebe.source-tree.v1",
        "alphahebe-source-tree-json",
        "1",
    )


def commit(repository, name, payload, parent=None):
    parents = (parent.version_id,) if parent else ()
    attempt = repository.record_attempt(
        run_id="run",
        method_id="fixture",
        status="materialized",
        parent_version_ids=parents,
        idempotency_key=f"attempt-{name}",
    )
    return repository.commit_artifact(
        run_id="run",
        attempt_id=attempt.attempt_id,
        payload=payload,
        parent_version_ids=parents,
        idempotency_key=f"version-{name}",
    )


@pytest.fixture
def history(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("run", {"fixture": "public constructed"})
    first = commit(repository, "first", source_payload())
    second = commit(repository, "second", source_payload("print(2)\n"), first)
    return repository, first, second


def restore(repository, previous, selected, destination, key="switch"):
    return restore_version(
        repository,
        run_id="run",
        version_id=selected.version_id,
        destination=destination,
        expected_previous_version_id=previous.version_id,
        reason="choose retained version",
        idempotency_key=key,
    )


def test_complete_source_export_preserves_bytes_modes_and_runs(history, tmp_path):
    repository, first, _ = history
    target = materialize_version(repository, first.version_id, tmp_path / "export")
    assert (target / "agent.py").read_bytes() == b"print(1)\n"
    assert stat.S_IMODE((target / "agent.py").stat().st_mode) == 0o755
    assert subprocess.check_output([sys.executable, str(target / "agent.py")], text=True) == "1\n"
    assert payload_files(repository.load_payload(first.version_id)) == {"agent.py": b"print(1)\n"}
    with pytest.raises(FileExistsError):
        materialize_version(repository, first.version_id, target)


def test_opaque_codec_is_portable_not_claimed_executable(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("run", {})
    payload = ArtifactPayload(
        b"opaque", "skill", "fixture", "text/plain", "fixture.v1", "utf8", "1"
    )
    version = commit(repository, "opaque", payload)
    target = materialize_version(repository, version.version_id, tmp_path / "export")
    assert (target / "payload.bin").read_bytes() == b"opaque"
    assert not list(repository.list_executions("run"))


def test_explicit_provider_materializer_uses_complete_payload(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("run", {})
    payload = ArtifactPayload(b"custom", "tool", "fixture", "text/plain", "fixture.v1", "utf8", "1")
    version = commit(repository, "custom", payload)

    class Adapter:
        def __call__(self, actual):
            return {"skill/SKILL.md": MaterializedFile(actual.content)}

        def encode(self, files):
            return ArtifactPayload(
                files["skill/SKILL.md"].content,
                "tool",
                "fixture",
                "text/plain",
                "fixture.v1",
                "utf8",
                "1",
            )

    target = materialize_version(
        repository, version.version_id, tmp_path / "export", materializer=Adapter()
    )
    assert (target / "skill/SKILL.md").read_bytes() == b"custom"


def test_corrupt_cas_is_rejected_before_export(history, tmp_path):
    repository, first, _ = history
    (repository.blob_root / first.artifact_digest[:2] / first.artifact_digest[2:]).write_bytes(
        b"bad"
    )
    with pytest.raises(IntegrityError):
        materialize_version(repository, first.version_id, tmp_path / "export")
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("name", ["../outside", "/absolute", ".git/config", "a/../outside", "a\\b"])
def test_source_payload_cannot_escape_export(name, tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("run", {})
    version = commit(repository, "unsafe", source_payload(name=name))
    with pytest.raises(ValueError):
        materialize_version(repository, version.version_id, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_export_rejects_symlink_destination_and_repository_overlap(history, tmp_path):
    repository, first, _ = history
    actual = tmp_path / "actual"
    actual.mkdir()
    link = tmp_path / "link"
    link.symlink_to(actual, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        materialize_version(repository, first.version_id, link / "export")
    with pytest.raises(ValueError, match="repository"):
        materialize_version(repository, first.version_id, repository.root / "export")


def test_restore_keeps_backup_and_is_idempotent_without_new_execution(history, tmp_path):
    repository, first, second = history
    target = materialize_version(repository, first.version_id, tmp_path / "selected")
    result = restore(repository, first, second, target)
    backup = Path(result["metadata"]["backup"])
    assert (target / "agent.py").read_bytes() == b"print(2)\n"
    assert (backup / "agent.py").read_bytes() == b"print(1)\n"
    assert repository.current_version("run") == second.version_id
    boundary = repository.high_water_mark("run")
    assert restore(repository, first, second, target) == result
    assert repository.high_water_mark("run") == boundary
    assert repository.list_executions("run") == ()
    with pytest.raises(IdempotencyConflict):
        restore(repository, first, first, target)


def test_restore_rejects_changed_target_and_records_failed_switch(history, tmp_path):
    repository, first, second = history
    target = materialize_version(repository, first.version_id, tmp_path / "selected")
    (target / "agent.py").write_text("uncommitted edit")
    with pytest.raises(IntegrityError):
        restore(repository, first, second, target)
    assert (target / "agent.py").read_text() == "uncommitted edit"
    assert repository.current_version("run") == first.version_id
    assert repository.list_selections("run")[-1]["status"] == "failed"


def test_restore_install_failure_rolls_back_without_selecting(history, tmp_path, monkeypatch):
    repository, first, second = history
    target = materialize_version(repository, first.version_id, tmp_path / "selected")
    replace = os.replace

    def fail_new_tree(source, destination):
        if Path(source).name.startswith(".selected.restore-") and Path(destination) == target:
            raise OSError("constructed install failure")
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_new_tree)
    with pytest.raises(OSError, match="constructed"):
        restore(repository, first, second, target)
    assert (target / "agent.py").read_bytes() == b"print(1)\n"
    assert repository.current_version("run") == first.version_id
    failure = repository.list_selections("run")[-1]
    assert failure["status"] == "failed"
    assert Path(failure["metadata"]["stage"]).is_dir()
    boundary = repository.high_water_mark("run")
    with pytest.raises(RepositoryError, match="previous restore failed"):
        restore(repository, first, second, target)
    assert repository.high_water_mark("run") == boundary


def test_restore_ledger_failure_also_rolls_back(history, tmp_path, monkeypatch):
    repository, first, second = history
    target = materialize_version(repository, first.version_id, tmp_path / "selected")
    record = repository.record_selection

    def fail_complete(**kwargs):
        if kwargs.get("status", "complete") == "complete":
            raise RepositoryError("constructed ledger failure")
        return record(**kwargs)

    monkeypatch.setattr(repository, "record_selection", fail_complete)
    with pytest.raises(RepositoryError, match="ledger"):
        restore(repository, first, second, target)
    assert (target / "agent.py").read_bytes() == b"print(1)\n"
    assert repository.current_version("run") == first.version_id


def test_interrupted_intent_fails_closed_without_moving_files(history, tmp_path):
    repository, first, second = history
    target = materialize_version(repository, first.version_id, tmp_path / "selected")
    from alphahebe._internal.json_file import digest

    key = "interrupted"
    restore_id = digest({"run_id": "run", "idempotency_key": key})[:24]
    repository.record_attempt(
        run_id="run",
        method_id="history.restore",
        status="proposed",
        parent_version_ids=(first.version_id,),
        proposal={},
        method_candidate_id=restore_id,
        idempotency_key="constructed-crash-intent",
    )
    with pytest.raises((RepositoryError, IdempotencyConflict)):
        restore(repository, first, second, target, key)
    assert (target / "agent.py").read_bytes() == b"print(1)\n"


def test_fork_retains_exact_version_and_origin_not_old_scores(history):
    repository, first, second = history
    repository.begin_execution(
        run_id="run",
        artifact_version_id=second.version_id,
        envelope={"model": "constructed"},
        idempotency_key="old-execution",
    )
    branched = fork_version(
        repository,
        first.version_id,
        new_run_id="branch",
        manifest={"objective": "new experiment"},
        reason="explore another branch",
        idempotency_key="branch-origin",
    )
    assert branched.artifact_digest == first.artifact_digest
    assert branched.parent_version_ids == ()
    assert repository.load_payload(branched.version_id) == repository.load_payload(first.version_id)
    assert branched.mutation["origin"]["version_id"] == first.version_id
    assert repository.get_run("branch").manifest["fork"]["run_id"] == "run"
    assert repository.list_executions("branch") == ()
    assert (
        fork_version(
            repository,
            first.version_id,
            new_run_id="branch",
            manifest={"objective": "new experiment"},
            reason="explore another branch",
            idempotency_key="branch-origin",
        )
        == branched
    )


def test_lossy_or_non_reversible_provider_materializer_is_rejected(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("run", {})
    payload = ArtifactPayload(
        b"retained", "tool", "fixture", "text/plain", "fixture.v1", "utf8", "1"
    )
    version = commit(repository, "custom", payload)

    class Lossy:
        def __call__(self, actual):
            return {"value": MaterializedFile(actual.content[:1])}

        def encode(self, files):
            return ArtifactPayload(
                files["value"].content,
                "tool",
                "fixture",
                "text/plain",
                "fixture.v1",
                "utf8",
                "1",
            )

    with pytest.raises(IntegrityError, match="complete payload"):
        materialize_version(
            repository, version.version_id, tmp_path / "lossy", materializer=Lossy()
        )
    with pytest.raises(TypeError, match="roundtrip"):
        materialize_version(
            repository,
            version.version_id,
            tmp_path / "one-way",
            materializer=lambda actual: {"value": MaterializedFile(actual.content)},
        )
    assert not (tmp_path / "lossy").exists()
    assert not (tmp_path / "one-way").exists()


def test_restore_actual_process_exit_retains_backup_and_refuses_blind_retry(history, tmp_path):
    repository, first, second = history
    target = materialize_version(repository, first.version_id, tmp_path / "selected")
    script = """
import os,sys
from pathlib import Path
from alphahebe.runs.repository import RunRepository
from alphahebe.runs.restoration import restore_version
original = os.replace
def interrupt(source, destination):
    result = original(source, destination)
    if ".backup-" in Path(destination).name:
        os._exit(23)
    return result
os.replace = interrupt
restore_version(
    RunRepository(sys.argv[1]), run_id="run", version_id=sys.argv[3],
    destination=sys.argv[4], expected_previous_version_id=sys.argv[2],
    reason="choose retained version", idempotency_key="process-exit",
)
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(repository.root),
            first.version_id,
            second.version_id,
            str(target),
        ],
        check=False,
        timeout=15,
    )
    assert completed.returncode == 23
    assert not target.exists()
    backups = list(tmp_path.glob(".selected.backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "agent.py").read_bytes() == b"print(1)\n"
    assert repository.current_version("run") == first.version_id
    boundary = repository.high_water_mark("run")
    with pytest.raises(RepositoryError, match="unfinished restore intent"):
        restore(repository, first, second, target, "process-exit")
    assert repository.high_water_mark("run") == boundary
    assert (backups[0] / "agent.py").read_bytes() == b"print(1)\n"


def test_fork_cannot_relabel_the_original_run(history):
    repository, first, _ = history
    boundary = repository.high_water_mark("run")
    with pytest.raises(ValueError, match="different run"):
        fork_version(
            repository,
            first.version_id,
            new_run_id="run",
            reason="not a new run",
            idempotency_key="invalid-same-run",
        )
    assert repository.high_water_mark("run") == boundary
