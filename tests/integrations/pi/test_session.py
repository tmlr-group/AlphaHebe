"""Synthetic transport fixture exercising the actual Pi SDK when installed."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

import pytest

from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession, PiSessionError
from alphahebe.optimizer.contracts import OptimizerTool
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.skills import SkillBundle, load_skill


def test_config_requires_explicit_auth_and_rejects_credential_urls():
    with pytest.raises(ValueError, match="exactly one"):
        PiOptimizerConfig(provider="openai", model="example")
    with pytest.raises(ValueError, match="without credentials"):
        PiOptimizerConfig(
            provider="local",
            model="example",
            api_key_env="TEST_KEY",
            base_url="https://u:p@test/v1",
        )
    with pytest.raises(ValueError, match="builtin openai-codex"):
        PiOptimizerConfig(provider="other", model="example", codex_auth_file=Path("auth.json"))
    with pytest.raises(ValueError, match="overrides require a custom"):
        PiOptimizerConfig(
            provider="openai-codex", model="example", api_key_env="KEY", max_tokens=100
        )


def test_codex_token_is_read_only_and_must_cover_deadline(tmp_path):
    claims = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + 5000}).encode()).decode()
    token = f"header.{claims}.signature"
    auth = tmp_path / "auth.json"
    content = json.dumps({"tokens": {"access_token": token, "refresh_token": "never-copied"}})
    auth.write_text(content)
    config = PiOptimizerConfig(provider="openai-codex", model="example", codex_auth_file=auth)
    assert PiOptimizerSession(config)._credential() == token
    assert auth.read_text() == content
    too_long = PiOptimizerConfig(
        provider="openai-codex", model="example", codex_auth_file=auth, timeout_seconds=6000
    )
    with pytest.raises(PiSessionError, match="expires before"):
        PiOptimizerSession(too_long)._credential()


def test_preflight_checks_runtime_and_auth_without_sdk_launch_or_secret_return(
    tmp_path, monkeypatch
):
    from alphahebe.integrations.pi import session as module

    (tmp_path / "package.json").write_text(
        json.dumps({"name": "@earendil-works/pi-coding-agent", "version": "0.85.1"})
    )
    monkeypatch.setenv("PREFLIGHT_KEY", "synthetic-preflight-secret")
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="fixture",
            model="fixture",
            sdk_path=tmp_path,
            node=sys.executable,
            api_key_env="PREFLIGHT_KEY",
        )
    )
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *a, **k: pytest.fail("No process launch")
    )
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "v22.19.0\n", ""),
    )
    assert session.preflight() == session.identity
    assert "synthetic-preflight-secret" not in json.dumps(session.preflight())
    monkeypatch.delenv("PREFLIGHT_KEY")
    with pytest.raises(PiSessionError, match="Missing credential"):
        session.preflight()
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    with pytest.raises(PiSessionError, match="Node.js is unavailable"):
        session.preflight()
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "@earendil-works/pi-coding-agent", "version": "0.0.0"})
    )
    with pytest.raises(PiSessionError, match="exactly"):
        session.preflight()


@pytest.mark.parametrize("version", ["v18.20.8", "v22.18.0", "Python 3.12", "v22.19.0-rc.1"])
def test_old_or_non_node_runtime_rejected_before_sdk_or_credentials(version, monkeypatch):
    from alphahebe.integrations.pi import session as module

    monkeypatch.setattr(module.shutil, "which", lambda _: "/explicit/node")

    def version_probe(argv, **kwargs):
        assert argv == ["/explicit/node", "--version"]
        assert kwargs["env"] == {"PATH": os.defpath}
        assert kwargs["timeout"] == 10
        return subprocess.CompletedProcess(argv, 0, version, "")

    monkeypatch.setattr(module.subprocess, "run", version_probe)
    session = PiOptimizerSession(
        PiOptimizerConfig(provider="fixture", model="fixture", api_key_env="MISSING_KEY")
    )
    with pytest.raises(PiSessionError, match="Node.js >=22.19.0"):
        session.run("task", system_prompt="system", skills=[], tools=[])


def test_bridge_content_change_invalidates_resume_before_model_call(tmp_path, monkeypatch):
    from alphahebe.integrations.pi import session as implementation

    monkeypatch.setattr(implementation, "_MODULE_DIR", tmp_path)
    (tmp_path / "bridge.mjs").write_text("// synthetic bridge revision one\n")
    (tmp_path / "auth.mjs").write_text("// synthetic auth revision one\n")
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n")
    session = PiOptimizerSession(
        PiOptimizerConfig(provider="local", model="fixture", api_key_env="UNUSED_KEY")
    )
    original = session.identity
    SearchJournal(tmp_path / "journal.json", {"session": original})
    (tmp_path / "bridge.mjs").write_text("// synthetic bridge revision two\n")
    changed = session.identity
    assert changed["bridge_sha256"] != original["bridge_sha256"]
    assert changed["runtime_lock_sha256"] == original["runtime_lock_sha256"]
    assert changed["auth_bridge_sha256"] == original["auth_bridge_sha256"]
    with pytest.raises(ValueError, match="identity changed"):
        SearchJournal(tmp_path / "journal.json", {"session": changed}, resume=True)
    (tmp_path / "auth.mjs").write_text("// changed auth adapter\n")
    assert session.identity["auth_bridge_sha256"] != original["auth_bridge_sha256"]


def test_skill_tampering_and_builtin_tools_rejected_before_launch():
    session = PiOptimizerSession(
        PiOptimizerConfig(provider="example", model="example", api_key_env="MISSING_KEY")
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        session.run(
            "task", system_prompt="system", skills=[SkillBundle("skill", "edited", "bad")], tools=[]
        )
    tool = OptimizerTool("bash", "unbounded", {"type": "object"}, lambda _: {})
    with pytest.raises(ValueError, match="Builtin"):
        session.run("task", system_prompt="system", skills=[], tools=[tool])


@pytest.fixture
def real_pi():
    sdk = Path(
        os.environ.get(
            "ALPHAHEBE_TEST_PI_SDK",
            Path(__file__).parents[3]
            / "alphahebe/integrations/pi/node_modules/@earendil-works/pi-coding-agent",
        )
    )
    node = shutil.which(os.environ.get("ALPHAHEBE_TEST_NODE") or "node")
    if not node or not (sdk / "package.json").is_file():
        pytest.skip(
            "Install pinned Pi SDK and set ALPHAHEBE_TEST_NODE to run real SDK transport tests"
        )
    return node, sdk


def test_builtin_codex_resolves_access_only_oauth_without_refresh(real_pi, tmp_path):
    node, sdk = real_pi
    adapter = files("alphahebe.integrations.pi").joinpath("auth.mjs")
    script = """
      import { pathToFileURL } from 'node:url';
      const { readOnlyCodexCredentials } = await import(pathToFileURL(process.argv[1]));
      const { ModelRuntime } = await import(pathToFileURL(process.argv[2] + '/dist/index.js'));
      const payload = JSON.stringify({exp: Date.now()/1000 + 3600});
      const claims = Buffer.from(payload).toString('base64url');
      const token = `header.${claims}.signature`;
      const credentials = readOnlyCodexCredentials(token);
      const entry = await credentials.read('openai-codex');
      if ('refresh' in entry) throw new Error('Refresh token must not exist');
      let mutationsRejected = 0;
      for (const operation of ['modify', 'delete']) {
        try { await credentials[operation]('openai-codex'); }
        catch { mutationsRejected++; }
      }
      const runtime = await ModelRuntime.create({credentials, modelsPath: null,
        allowModelNetwork: false, refreshOnCreate: false});
      const result = await runtime.getAuth('openai-codex');
      console.log(JSON.stringify({resolved:result?.auth.apiKey === token, mutationsRejected}));
    """
    completed = subprocess.run(
        [node, "--input-type=module", "-e", script, str(adapter), str(sdk)],
        env={"PATH": str(Path(node).parent), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert json.loads(completed.stdout) == {"resolved": True, "mutationsRejected": 2}


@pytest.fixture
def model_server():
    requests = []
    control = {"mode": "success"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if control["mode"] == "error":
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"denied synthetic-secret"}}')
                return
            if control["mode"] == "stall":
                time.sleep(2)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            has_result = any(message.get("role") == "tool" for message in request["messages"])
            if has_result:
                delta = {"content": "Controller evidence confirms the candidate was evaluated."}
                reason = "stop"
            else:
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_test_1",
                            "type": "function",
                            "function": {
                                "name": "read_evidence",
                                "arguments": '{"candidate":"c0"}',
                            },
                        }
                    ]
                }
                reason = "tool_calls"
            chunk = {
                "id": "synthetic",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "synthetic",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
            chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests, control
    finally:
        server.shutdown()
        server.server_close()


def test_real_pi_runs_only_controller_tools_and_loads_exact_skills(
    real_pi, model_server, monkeypatch
):
    node, sdk = real_pi
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret-never-log")
    events = []

    def evidence(arguments):
        assert events[-1]["type"] == "tool_call"  # journal before side effect
        assert arguments == {"candidate": "c0"}
        return {"score": 0.5, "execution_id": "synthetic-execution"}

    tool = OptimizerTool(
        "read_evidence",
        "Read a candidate's authorized evidence",
        {
            "type": "object",
            "properties": {"candidate": {"type": "string"}},
            "required": ["candidate"],
            "additionalProperties": False,
        },
        evidence,
    )
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=30,
        )
    )
    skills = [load_skill("gepa"), load_skill("diagnose")]
    result = session.run(
        "Inspect c0 evidence.",
        system_prompt="Only use controller tools.",
        skills=skills,
        tools=[tool],
        on_event=events.append,
    )
    assert "Controller evidence" in result.text
    assert len(requests) == 2
    assert result.usage["model_calls"] == 2
    assert result.usage["reported_cost"] is None
    assert result.identity["max_tokens"] == 16384
    assert requests[0].get("max_tokens", requests[0].get("max_completion_tokens")) == 16384
    assert all(
        [t["function"]["name"] for t in request["tools"]] == ["read_evidence"]
        for request in requests
    )
    rendered = json.dumps(requests[0]["messages"])
    for skill in skills:
        assert skill.sha256 in rendered
        assert skill.instructions in requests[0]["messages"][0]["content"]
    started = next(event for event in events if event["type"] == "session_started")
    assert started["tools"] == ["read_evidence"]
    assert started["sdk"] == "0.85.1"
    assert "synthetic-secret-never-log" not in json.dumps(events)


def test_controller_error_aborts_real_session_not_a_success(real_pi, model_server, monkeypatch):
    node, sdk = real_pi
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")

    def fail(_args):
        raise RuntimeError("unsafe detail synthetic-secret")

    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=30,
        )
    )
    with pytest.raises(PiSessionError, match="RuntimeError") as error:
        session.run(
            "Read evidence",
            system_prompt="Test",
            skills=[],
            tools=[OptimizerTool("read_evidence", "Test", {"type": "object"}, fail)],
        )
    assert "synthetic-secret" not in str(error.value)
    assert len(requests) == 1


def test_provider_failure_is_not_retried_or_reported_as_success(real_pi, model_server, monkeypatch):
    node, sdk = real_pi
    url, requests, control = model_server
    control["mode"] = "error"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    events = []
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=30,
        )
    )
    with pytest.raises(PiSessionError, match="model session failed"):
        session.run("Reply", system_prompt="Test", skills=[], tools=[], on_event=events.append)
    assert len(requests) == 1
    assert not any(event["type"] == "result" for event in events)
    assert "synthetic-secret" not in json.dumps(events)
    assert any(event["type"] == "error" for event in events)


def test_session_deadline_terminates_sdk_process(real_pi, model_server, monkeypatch):
    from alphahebe.integrations.pi import session as runtime

    node, sdk = real_pi
    url, _, control = model_server
    control["mode"] = "stall"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    monkeypatch.setenv("UNRELATED_CREDENTIAL", "must-not-be-inherited")
    original_popen = runtime.subprocess.Popen
    processes = []

    def capture(*args, **kwargs):
        assert "UNRELATED_CREDENTIAL" not in kwargs["env"]
        if args[0] == [node, "--version"]:
            return original_popen(*args, **kwargs)
        assert kwargs["start_new_session"] is True
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(runtime.subprocess, "Popen", capture)
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=1,
        )
    )
    with pytest.raises(TimeoutError, match="deadline"):
        session.run("Reply", system_prompt="Test", skills=[], tools=[])
    assert len(processes) == 1
    assert processes[0].poll() is not None
