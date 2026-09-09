"""Filesystem isolation and bounded proposer lifetime without model calls."""

import json
import os
import shutil
import subprocess

import pytest

from alphahebe.integrations.codex import CodexProposer
from alphahebe.methods.meta_harness.contracts import ProposalRequest


@pytest.fixture
def proposer(tmp_path):
    if not all(shutil.which(name) for name in ("codex", "node", "bwrap")):
        pytest.skip("Optional Codex/Node/Bubblewrap runtime is not installed")
    return CodexProposer(
        workspace=tmp_path / "sessions",
        model="fixture",
        base_url="http://unused/v1",
        api_key_env="HEBE_TEST_KEY",
        timeout_seconds=0.2,
    )


def test_real_mount_namespace_hides_host_and_freezes_inputs(proposer, tmp_path):
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.mkdir()
    outputs.mkdir()
    secret = tmp_path / "heldout-private"
    secret.write_text("must never be mounted")
    (inputs / "request.json").write_text("training")
    command = proposer.command(inputs, outputs)
    index = command.index(
        str(__import__("pathlib").Path("/runtime/node") / proposer.codex_relative)
    )
    script = (
        'test -r /input/request.json && test ! -e "$1" && '
        "test ! -e /home/weikaihuang && test ! -e /data2 && "
        "! touch /input/forbidden && touch /workspace/allowed"
    )
    result = subprocess.run(
        [*command[:index], "/bin/sh", "-c", script, "sh", str(secret)],
        env={"LANG": "C.UTF-8"},
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert (outputs / "allowed").exists()
    assert not (inputs / "forbidden").exists()


def test_timeout_is_recorded_and_never_returns_a_candidate(proposer, monkeypatch):
    monkeypatch.setenv("HEBE_TEST_KEY", "test-only")
    monkeypatch.setattr(proposer, "command", lambda *_: ["/bin/sh", "-c", "sleep 10"])
    with pytest.raises(subprocess.TimeoutExpired):
        proposer.propose(ProposalRequest(1, "x", {}, (), {}))
    state = proposer.workspace / "iteration-000001/status.json"
    assert state.is_file() and '"status":"failed"' in state.read_text()
    assert "test-only" not in state.read_text()


def test_no_ambient_auth_forwarding(proposer, monkeypatch):
    monkeypatch.delenv("HEBE_TEST_KEY", raising=False)
    monkeypatch.setenv("UNRELATED_SECRET", "not-for-proposer")
    with pytest.raises(ValueError, match="credential"):
        proposer.propose(ProposalRequest(1, "x", {}, (), {}))
    assert os.environ["UNRELATED_SECRET"] == "not-for-proposer"


def test_explicit_login_is_read_only_and_does_not_mount_its_directory(proposer, tmp_path):
    auth = tmp_path / "auth.json"
    original = json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "fixture"}})
    auth.write_text(original)
    selected = CodexProposer(workspace=tmp_path / "login-sessions", model="fixture", auth_file=auth)
    inputs, output = tmp_path / "login-input", tmp_path / "login-output"
    inputs.mkdir()
    output.mkdir()
    command = selected.command(inputs, output)
    binary = str(__import__("pathlib").Path("/runtime/node") / selected.codex_relative)
    index = command.index(binary)
    result = subprocess.run(
        [
            *command[:index],
            "/bin/sh",
            "-c",
            'test -r /home/proposer/.codex/auth.json && ! test -e "$1" && '
            "! echo overwrite > /home/proposer/.codex/auth.json",
            "sh",
            str(tmp_path),
        ],
        env={"LANG": "C.UTF-8"},
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert auth.read_text() == original
