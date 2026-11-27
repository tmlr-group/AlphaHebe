"""Worker lease cleanup targets explicit native container identity, never global Docker state."""

import json

import pytest

from alphahebe.integrations.diana.models import opencode_worker


def test_missing_lease_does_not_touch_docker(tmp_path, monkeypatch):
    monkeypatch.setattr(
        opencode_worker.subprocess, "check_output", lambda *a, **k: pytest.fail("docker")
    )
    opencode_worker.cleanup_worker(tmp_path)


def test_lease_records_actual_worker_once(tmp_path):
    opencode_worker.record_worker(tmp_path)
    with pytest.raises(FileExistsError):
        opencode_worker.record_worker(tmp_path)


@pytest.mark.parametrize("foreign", [False, True])
def test_cleanup_only_removes_verified_worker_containers(tmp_path, monkeypatch, foreign):
    (tmp_path / "opencode-worker.json").write_text(json.dumps({"pid": 123}))
    commands = []

    def listing(command, **kwargs):
        assert "name=^/alphadiana-opencode-123-" in command
        assert "label=alphadiana.component=opencode-controller" in command
        return "a" * 64 + (
            " alphadiana-opencode-999-10\n" if foreign else " alphadiana-opencode-123-10\n"
        )

    monkeypatch.setattr(opencode_worker.subprocess, "check_output", listing)
    monkeypatch.setattr(
        opencode_worker.subprocess, "run", lambda command, **kwargs: commands.append(command)
    )
    if foreign:
        with pytest.raises(ValueError, match="belong"):
            opencode_worker.cleanup_worker(tmp_path)
        assert not commands
    else:
        opencode_worker.cleanup_worker(tmp_path)
        assert commands == [["docker", "rm", "-f", "a" * 64]]


@pytest.mark.parametrize("pid", [True, 0, -1, "123"])
def test_bad_lease_never_dispatches_docker(tmp_path, monkeypatch, pid):
    (tmp_path / "opencode-worker.json").write_text(json.dumps({"pid": pid}))
    monkeypatch.setattr(
        opencode_worker.subprocess, "check_output", lambda *a, **k: pytest.fail("docker")
    )
    with pytest.raises(ValueError):
        opencode_worker.cleanup_worker(tmp_path)
