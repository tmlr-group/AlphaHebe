"""Filesystem isolation and bounded proposer lifetime without model calls."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from alphahebe._internal.source_check import NATIVE_SYNTAX_CHECK
from alphahebe.integrations.providers.codex import CodexProposer
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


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
    assert 'model_providers.hebe.wire_api="responses"' in command
    assert "/runtime/tools/bwrap" in command
    assert "/runtime/tools:/runtime/node/bin:/usr/bin:/bin" in command
    index = command.index("exec") - 1
    host_home = os.path.expanduser("~")
    hidden_home = host_home if host_home != "/home/proposer" else "/nonexistent"
    script = (
        'test -r /input/request.json && test ! -e "$1" && test ! -e "$2" && '
        "! touch /input/forbidden && touch /workspace/allowed"
    )
    result = subprocess.run(
        [*command[:index], "/bin/sh", "-c", script, "sh", str(secret), hidden_home],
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
    index = command.index("exec") - 1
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


@pytest.mark.parametrize("fault", [None, "syntax", "behavior", "javascript-types", "top-level"])
def test_pi_local_validation_commands_work_inside_proposer_namespace(proposer, tmp_path, fault):
    """The prescribed syntax and mocked-hook checks need no evaluator or Pi install."""
    inputs, output = tmp_path / "input", tmp_path / "output"
    inputs.mkdir()
    (inputs / "check_pi_syntax.mjs").write_text(NATIVE_SYNTAX_CHECK)
    checks = output / "checks"
    checks.mkdir(parents=True)
    source = """export default function(pi: { on: Function }) {
      pi.on("before_agent_start", async (event: { systemPrompt: string }) => ({
        systemPrompt: event.systemPrompt + " Check arithmetic."
      }));
    }
    """
    if fault == "syntax":
        source = "export default function("
    elif fault == "behavior":
        source = source.replace(
            "systemPrompt: event.systemPrompt +", "wrongField: event.systemPrompt +"
        )
    if fault == "top-level":
        source = "throw new Error('Syntax checks must not evaluate candidate code');\n" + source
    filename = "candidate.js" if fault == "javascript-types" else "candidate.ts"
    (checks / filename).write_text(source)
    (checks / "check.mjs").write_text("""
      import assert from 'node:assert/strict';
      import extension from './candidate.ts';
      const hooks = new Map();
      extension({on(name, callback) { hooks.set(name, callback); }});
      assert.deepEqual([...hooks.keys()], ['before_agent_start']);
      const result = await hooks.get('before_agent_start')({systemPrompt: 'seed'});
      assert.equal(result.systemPrompt, 'seed Check arithmetic.');
    """)
    command = proposer.command(inputs, output)
    binary = str(proposer.codex_target)
    # Match the inner Codex tool sandbox as well as the outer mount namespace.
    # The former exposed a child-checker EPERM that outer-only tests missed.
    prefix = [
        *command[: command.index("exec") - 1],
        binary,
        "sandbox",
        "-c",
        'sandbox_mode="workspace-write"',
        "--",
    ]
    syntax = subprocess.run(
        [
            *prefix,
            "/runtime/node/bin/node",
            "--experimental-vm-modules",
            "/input/check_pi_syntax.mjs",
            f"/workspace/checks/{filename}",
        ],
        env={"LANG": "C.UTF-8"},
        capture_output=True,
        timeout=15,
    )
    assert (syntax.returncode == 0) == (fault not in {"syntax", "javascript-types"}), (
        syntax.stderr.decode()
    )
    if fault not in {"syntax", "javascript-types"}:
        behavior = subprocess.run(
            [
                *prefix,
                "/runtime/node/bin/node",
                "--experimental-strip-types",
                "/workspace/checks/check.mjs",
            ],
            env={"LANG": "C.UTF-8"},
            capture_output=True,
            timeout=15,
        )
        assert (behavior.returncode == 0) == (fault is None), behavior.stderr.decode()
    assert (checks / filename).read_text() == source


def test_isolation_flag_version_gate_is_numeric():
    from alphahebe.integrations.providers.codex import _supports_isolation_flags

    assert _supports_isolation_flags("codex-cli 0.156.0") is True
    assert _supports_isolation_flags("codex-cli 0.45.0") is True
    assert _supports_isolation_flags("codex-cli 10.44.0") is True  # not 0.44
    assert _supports_isolation_flags("codex-cli 0.44.0") is False
    assert _supports_isolation_flags("codex-cli 0.44.1") is False
    assert _supports_isolation_flags("") is True  # unparseable keeps flags


def test_bounded_continuation_finishes_a_partial_proposal(tmp_path, monkeypatch):
    proposer = object.__new__(CodexProposer)
    proposer.workspace = tmp_path / "sessions"
    proposer.api_key_env = None
    proposer.proxy_env = None
    proposer.timeout = 10
    proposer.max_attempts = 3
    proposer.attempt_timeout = None
    proposer.identity = {"provider": "fixture"}
    script = """import json, pathlib, sys
output = pathlib.Path(sys.argv[1])
marker = output / 'partial'
if not marker.exists():
    marker.write_text('in-progress check')
else:
    (output / 'proposal.json').write_text(json.dumps({
        'parent': 'baseline', 'files': {'candidate.ts': 'export default () => {}'},
        'rationale': 'checked the candidate'}))
"""
    monkeypatch.setattr(
        proposer, "command", lambda _inputs, output: [sys.executable, "-c", script, str(output)]
    )
    result = proposer.propose(ProposalRequest(1, "x", {}, (), {}))
    assert result.parent == "baseline"
    assert result.interaction["attempts"] == 2
    session = proposer.workspace / "iteration-000001"
    assert (session / "events-002.jsonl").is_file()
    assert json.loads((session / "status.json").read_text())["status"] == "complete"


def test_bounded_continuation_fails_without_proposal(tmp_path, monkeypatch):
    proposer = object.__new__(CodexProposer)
    proposer.workspace = tmp_path / "sessions"
    proposer.api_key_env = None
    proposer.proxy_env = None
    proposer.timeout = 10
    proposer.max_attempts = 2
    proposer.attempt_timeout = None
    proposer.identity = {"provider": "fixture"}
    monkeypatch.setattr(proposer, "command", lambda *_: [sys.executable, "-c", "pass"])
    with pytest.raises(ValueError, match="2 attempts"):
        proposer.propose(ProposalRequest(1, "x", {}, (), {}))
    session = proposer.workspace / "iteration-000001"
    assert json.loads((session / "status.json").read_text())["status"] == "failed"


def test_timed_out_attempt_continues_from_the_same_workspace(tmp_path, monkeypatch):
    proposer = object.__new__(CodexProposer)
    proposer.workspace = tmp_path / "sessions"
    proposer.api_key_env = None
    proposer.proxy_env = None
    proposer.timeout = 5
    proposer.max_attempts = 2
    proposer.attempt_timeout = 0.2
    proposer.identity = {"provider": "fixture"}
    script = """import json, pathlib, sys, time
output = pathlib.Path(sys.argv[1])
marker = output / 'partial'
if not marker.exists():
    marker.write_text('checked source')
    time.sleep(10)
else:
    (output / 'proposal.json').write_text(json.dumps({
        'parent': 'baseline', 'files': {'candidate.ts': 'export default () => {}'},
        'rationale': marker.read_text()}))
"""
    monkeypatch.setattr(
        proposer, "command", lambda _inputs, output: [sys.executable, "-c", script, str(output)]
    )
    result = proposer.propose(ProposalRequest(1, "x", {}, (), {}))
    assert result.interaction["attempts"] == 2
    status = json.loads((proposer.workspace / "iteration-000001/status.json").read_text())
    assert status["status"] == "complete"
    assert [item["timed_out"] for item in status["attempts"]] == [True, False]


def test_malformed_model_tool_args_get_one_bounded_retry(tmp_path, monkeypatch):
    proposer = object.__new__(CodexProposer)
    proposer.workspace = tmp_path / "sessions"
    proposer.api_key_env = None
    proposer.proxy_env = None
    proposer.timeout = 5
    proposer.max_attempts = 2
    proposer.attempt_timeout = None
    proposer.identity = {"provider": "fixture"}
    script = """import json, pathlib, sys
output = pathlib.Path(sys.argv[1])
marker = output / 'partial'
if not marker.exists():
    marker.write_text('candidate inspected')
    print('failed to parse function arguments', file=sys.stderr)
    sys.exit(1)
(output / 'proposal.json').write_text(json.dumps({
    'parent': 'baseline', 'files': {'candidate.ts': 'export default () => {}'},
    'rationale': marker.read_text()}))
"""
    monkeypatch.setattr(
        proposer, "command", lambda _inputs, output: [sys.executable, "-c", script, str(output)]
    )
    result = proposer.propose(ProposalRequest(1, "x", {}, (), {}))
    assert result.interaction["attempts"] == 2
    attempts = json.loads((proposer.workspace / "iteration-000001/status.json").read_text())[
        "attempts"
    ]
    assert attempts[0]["recoverable_tool_failure"] is True


def test_standalone_release_mounts_code_mode_host(proposer, tmp_path):
    if proposer.codex_source is None:
        pytest.skip("Codex is installed under Node rather than as a standalone release")
    host = proposer.codex_source / "codex-code-mode-host"
    if not host.is_file():
        pytest.skip("This standalone release does not include a code-mode host")
    inputs, output = tmp_path / "input", tmp_path / "output"
    inputs.mkdir()
    output.mkdir()
    command = proposer.command(inputs, output)
    index = command.index(str(proposer.codex_source))
    assert command[index - 1 : index + 2] == [
        "--ro-bind",
        str(proposer.codex_source),
        "/runtime/codex-bin",
    ]
    result = subprocess.run(
        [
            *command[: command.index("exec") - 1],
            "/bin/sh",
            "-c",
            "test -x /runtime/codex-bin/codex-code-mode-host",
        ],
        env={"LANG": "C.UTF-8"},
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr.decode()
