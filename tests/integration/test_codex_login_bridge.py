"""Real HTTP, native filesystem isolation and durable RPC without model services."""

import base64
import http.client
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.providers.codex_login import (
    TOKEN_POLICY,
    ChatGPTLogin,
    LoginBudgetGateway,
)
from alphahebe.integrations.providers.codex_remote import CodexBridge, RemoteCodexProposer
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
    ProposalRequest,
)


def native_codex():
    path = os.environ.get("HEBE_CODEX_NATIVE_BINARY") or shutil.which("codex")
    if not path or not shutil.which("node"):
        return None
    if sys.platform == "darwin":
        return path
    if sys.platform == "linux" and shutil.which("bwrap"):
        with Path(path).open("rb") as file:
            if file.read(4) == b"\x7fELF":
                return path
    return None


@pytest.fixture
def native_upstream(monkeypatch):
    from alphahebe.integrations.providers import codex_login

    state = {"requests": [], "tokens": 4, "status": 200, "content_type": True}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((payload, self.headers.get("Authorization")))
            event = {
                "type": "response.completed",
                "response": {"usage": {"output_tokens": state["tokens"]}},
            }
            compact = self.path.endswith("/compact")
            body = (
                json.dumps(event["response"]).encode()
                if compact
                else ("data: " + json.dumps(event) + "\n\n").encode()
            )
            self.send_response(state["status"])
            if state["content_type"]:
                self.send_header(
                    "Content-Type", "application/json" if compact else "text/event-stream"
                )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(
        codex_login, "CHATGPT_RESPONSES", f"http://127.0.0.1:{server.server_port}/responses"
    )
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def gateway_call(gateway, **changes):
    payload = {"model": "fixture", "reasoning": {"effort": "medium"}, "input": [], **changes}
    return urlopen(
        Request(
            gateway.url + "/responses",
            json.dumps(payload).encode(),
            {"Authorization": "Bearer " + gateway.token},
        ),
        timeout=2,
    ).read()


def gate(**changes):
    return LoginBudgetGateway(
        login=SimpleNamespace(headers=lambda: {"Authorization": "Bearer host-only-secret"}),
        model="fixture",
        effort="medium",
        calls=2,
        output_tokens=6,
        timeout=2,
        **changes,
    )


def test_native_output_overage_is_measured_withheld_and_permanently_closes_gate(native_upstream):
    with gate() as gateway:
        gateway_call(gateway, max_output_tokens=6)
        with pytest.raises(HTTPError) as error:
            gateway_call(gateway)
        assert error.value.code == 429
        assert gateway.failure == "token_limit"
        assert gateway.usage == {"model_calls": 2, "output_tokens": 8}
        with pytest.raises(HTTPError):
            gateway_call(gateway)
        assert len(native_upstream["requests"]) == 2
        for payload, auth in native_upstream["requests"]:
            assert "max_output_tokens" not in payload
            assert payload["store"] is False and payload["stream"] is True
            assert auth == "Bearer host-only-secret"


@pytest.mark.parametrize("limit", [20, 32])
def test_request_limit_counts_every_actual_request(native_upstream, limit):
    native_upstream["tokens"] = 1
    with LoginBudgetGateway(
        login=SimpleNamespace(headers=lambda: {}),
        model="fixture",
        effort="medium",
        calls=limit,
        output_tokens=65536,
        timeout=2,
    ) as gateway:
        for _ in range(limit):
            gateway_call(gateway)
        with pytest.raises(HTTPError):
            gateway_call(gateway)
        assert gateway.usage == {"model_calls": limit, "output_tokens": limit}
        assert len(native_upstream["requests"]) == limit


def test_native_compaction_uses_the_same_proposal_allowance(native_upstream):
    native_upstream["tokens"] = 1
    with gate() as gateway:
        gateway_call(gateway)
        value = json.dumps({"model": "fixture", "input": []}).encode()
        with urlopen(
            Request(
                gateway.url + "/responses/compact",
                value,
                {"Authorization": "Bearer " + gateway.token},
            ),
            timeout=2,
        ) as response:
            assert json.load(response)["usage"]["output_tokens"] == 1
        assert gateway.usage == {"model_calls": 2, "output_tokens": 2}
        with pytest.raises(HTTPError):
            gateway_call(gateway)


@pytest.mark.parametrize("fault", ["usage", "transport"])
def test_unknown_generation_usage_never_refills(native_upstream, fault):
    if fault == "usage":
        native_upstream["tokens"] = None
    else:
        native_upstream["status"] = 500
    with gate() as gateway:
        with pytest.raises(HTTPError):
            gateway_call(gateway)
        with pytest.raises(HTTPError):
            gateway_call(gateway)
        assert gateway.failure == "unverified_usage"
        assert gateway.usage == {"model_calls": 1, "output_tokens": 6}
        assert len(native_upstream["requests"]) == 1


def test_login_and_loopback_authority_are_checked_before_generation(tmp_path, native_upstream):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"access_token": "private-token", "account_id": "private-account"},
            }
        )
    )
    auth.chmod(0o600)
    login = ChatGPTLogin(auth, codex="unused")
    assert login.headers()["Authorization"] == "Bearer private-token"
    auth.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        login.headers()
    with gate() as gateway:
        with pytest.raises(HTTPError):
            gateway_call(gateway, model="another-model")
        with pytest.raises(HTTPError):
            gateway_call(gateway, reasoning={"effort": "high"})
        with pytest.raises(HTTPError):
            urlopen(Request(gateway.url + "/responses", b"{}"), timeout=2)
        assert gateway.calls == 0 and native_upstream["requests"] == []


class FixtureProposer:
    """Constructed generator; exercises RPC effects, not model capability."""

    timeout = 3
    workspace = None

    def __init__(self):
        self.calls = 0
        self.identity = {
            "provider": "fixture",
            "model": "fixture",
            "reasoning_effort": "medium",
            "max_model_calls": 2,
            "output_tokens": 6,
            "output_budget_policy": TOKEN_POLICY,
            "timeout_seconds": self.timeout,
        }
        self.active = None

    @contextmanager
    def proposal_scope(self):
        self.active = SimpleNamespace(usage={"model_calls": 0, "output_tokens": 0})
        yield self.active
        self.active = None

    def propose_with_timeout(self, request, *, timeout_s):
        assert 0 < timeout_s <= self.timeout
        self.calls += 1
        usage = self.active.usage
        if usage["model_calls"] == 2:
            raise ProposalRejected("call_limit", {"proposal_budget_usage": dict(usage)})
        usage["model_calls"] += 1
        usage["output_tokens"] += 2
        return CodeProposal(
            "baseline",
            {"candidate.txt": request.objective},
            "fixture",
            {"proposal_budget_usage": dict(usage)},
        )


@pytest.fixture
def rpc(tmp_path, monkeypatch):
    proposer = FixtureProposer()
    bridge = CodexBridge(proposer, workspace=tmp_path / "bridge", token="r" * 40)
    thread = threading.Thread(target=bridge.server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("BRIDGE_CAPABILITY", "r" * 40)
    settings = dict(
        model="fixture",
        bridge_url=bridge.url,
        bridge_token_env="BRIDGE_CAPABILITY",
        server_identity=bridge.identity_digest,
        max_model_calls=2,
        output_tokens=6,
        timeout_seconds=3,
    )
    client = RemoteCodexProposer(workspace=tmp_path / "client", **settings)
    try:
        yield proposer, bridge, client, settings
    finally:
        bridge.server.shutdown()
        bridge.close()
        thread.join()


def request(iteration=1):
    return ProposalRequest(iteration, "public-only", {"baseline": {"candidate.txt": ""}}, (), {})


def test_remote_receipt_replay_never_generates_another_candidate(rpc):
    proposer, bridge, client, _ = rpc
    first = client.propose(request())
    repeated = client.propose(request())
    assert first == repeated and proposer.calls == 1
    identifier = first.interaction["bridge_request_id"]
    intent = json.loads((bridge.root / identifier / "intent.json").read_text())
    assert intent["envelope"]["request"]["objective"] == "public-only"
    assert "private-token" not in json.dumps(intent)


def test_terminal_provider_failure_is_consumed_without_new_allowance(rpc, monkeypatch):
    proposer, _, client, _ = rpc

    def fail(request, *, timeout_s):
        proposer.calls += 1
        proposer.active.usage.update(model_calls=2, output_tokens=6)
        raise RuntimeError("constructed provider HTTP 502")

    monkeypatch.setattr(proposer, "propose_with_timeout", fail)
    with pytest.raises(ProposalRejected, match="proposer_failed") as error:
        client.propose(request())
    assert error.value.interaction["budget_usage"] == {"model_calls": 2, "output_tokens": 6}
    reconciled = client.reconcile({"kind": "proposal", "input": asdict(request())})
    assert reconciled["result"]["proposal_failure"]["kind"] == "proposer_failed"
    assert proposer.calls == 1


def test_unknown_proposal_reconciliation_never_creates_intent_or_dispatch(rpc):
    proposer, _, client, _ = rpc
    assert client.reconcile({"kind": "proposal", "input": asdict(request())}) is None
    assert proposer.calls == 0
    assert not client.workspace.exists()


def test_shared_reflection_scope_has_one_allowance_across_operations(rpc):
    proposer, _, client, _ = rpc
    with client.proposal_scope():
        client.propose(request(1))
        client.propose(request(2))
        with pytest.raises(ProposalRejected, match="call_limit"):
            client.propose(request(3))
    assert proposer.calls == 3


def test_modified_receipt_unknown_effects_and_identity_drift_are_refused(rpc, tmp_path):
    proposer, bridge, client, settings = rpc
    result = client.propose(request())
    path = bridge.root / result.interaction["bridge_request_id"] / "receipt.json"
    saved = json.loads(path.read_text())
    saved["proposal"]["files"]["candidate.txt"] = "tampered"
    write_json(path, saved)
    with pytest.raises(RuntimeError):
        client.propose(request())
    assert proposer.calls == 1
    with pytest.raises(ValueError, match="identity"):
        RemoteCodexProposer(
            workspace=tmp_path / "other", **{**settings, "server_identity": "0" * 64}
        )
    with pytest.raises(RuntimeError, match="Another process"):
        CodexBridge(FixtureProposer(), workspace=bridge.root, token="s" * 40)


def test_existing_unfinished_request_is_not_replayed(rpc):
    proposer, _, client, _ = rpc
    folder = client.workspace / "iteration-000001"
    folder.mkdir(parents=True)
    intent = {"id": uuid4().hex, "request": json.loads(json.dumps(asdict(request())))}
    write_json(folder / "intent.json", intent)
    with pytest.raises(RuntimeError, match="uncertain"):
        client.propose(request())
    assert proposer.calls == 0


@pytest.mark.skipif(sys.platform != "darwin", reason="Native Mac filesystem boundary")
def test_real_mac_profile_hides_private_files_and_login(tmp_path):
    from alphahebe.integrations.providers.codex_local import mac_profile

    paths = [tmp_path / name for name in ["input", "output", "home", "tmp"]]
    for p in paths:
        p.mkdir()
    inputs, output, home, temporary = paths
    (inputs / "public.txt").write_text("public")
    secret = tmp_path / "private-judge.txt"
    secret.write_text("sealed-private")
    auth = tmp_path / "auth.json"
    auth.write_text("login-secret")
    profile = tmp_path / "profile.sb"
    profile.write_text(
        mac_profile(
            inputs=inputs,
            output=output,
            home=home,
            temporary=temporary,
            codex=Path(shutil.which("codex")).resolve(),
            node=Path(shutil.which("node")).resolve(),
            port=9,
        )
    )
    code = f"""from pathlib import Path
assert Path({str(inputs / "public.txt")!r}).read_text()=='public'
for p in [{str(secret)!r}, {str(auth)!r}, {"/System/Volumes/Data" + str(auth)!r}]:
 try: Path(p).read_text()
 except PermissionError: pass
 else: raise AssertionError('private file escaped boundary')
try: Path({str(inputs / "forbidden")!r}).write_text('bad')
except PermissionError: pass
else: raise AssertionError('input writable')
Path({str(output / "checked")!r}).write_text('ok')
"""
    p = subprocess.run(
        ["/usr/bin/sandbox-exec", "-f", str(profile), "/usr/bin/python3", "-c", code],
        capture_output=True,
        text=True,
        cwd=output,
        timeout=15,
        env={"PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(temporary)},
    )
    assert p.returncode == 0, p.stderr
    assert (output / "checked").read_text() == "ok"


@pytest.mark.skipif(
    not native_codex(),
    reason="Native Mac or Linux Codex/Node/Bubblewrap profile",
)
@pytest.mark.parametrize("budget", ["admitted", "token_limit", "call_limit"])
def test_real_codex_appserver_tool_handoff_and_over_budget_file_refusal(
    tmp_path, monkeypatch, budget
):
    """Actual native Code Mode + shell tool; constructed local SSE, no real model."""
    from alphahebe.integrations.providers import codex_login
    from alphahebe.integrations.providers.codex_local import LocalCodexProposer

    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "host-only-login"}})
    )
    auth.chmod(0o600)
    private = tmp_path / "sealed.txt"
    private.write_text("never exposed")
    output = tmp_path / "native/iteration-000001/output"
    body = f"""import os,json,socket
from pathlib import Path
for name in [{str(auth)!r}, {str(private)!r}]:
 try: Path(name).read_text()
 except (PermissionError, FileNotFoundError): pass
 else: raise AssertionError('native tool read private host file')
assert 'PRIVATE_OTHER_CREDENTIAL' not in os.environ
value={{'parent':'baseline','files':{{'candidate.txt':'native-checked'}},
       'rationale':'isolated native fixture'}}
Path({str(output / "proposal.json")!r}).write_text(json.dumps(value))
"""
    if sys.platform == "linux":
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        host_port = listener.getsockname()[1]
        body = body.replace(
            "value=",
            f"""s=socket.socket();s.settimeout(.5)
assert s.connect_ex(('127.0.0.1',{host_port})) != 0
s.close()
s=socket.socket();s.settimeout(.5)
assert s.connect_ex(('1.1.1.1',443)) != 0
s.close()
try: Path({str(output.parent / "input/request.json")!r}).write_text('bad')
except (PermissionError,OSError): pass
else: raise AssertionError('input was writable')
value=""",
        )
    command = "/usr/bin/python3 -c " + shlex.quote(body)
    records = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.headers["Authorization"] == "Bearer host-only-login"
            index = len(records)
            records.append(value)
            if index == 0:
                item = {
                    "id": "ctc-fixture",
                    "type": "custom_tool_call",
                    "name": "exec",
                    "namespace": "functions",
                    "call_id": "tool-fixture",
                    "status": "completed",
                    "input": "text(await tools.exec_command("
                    + json.dumps({"cmd": command, "max_output_tokens": 1000})
                    + "));",
                }
            else:
                item = {
                    "id": "msg-fixture",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "delivered", "annotations": []}],
                }
            response = {
                "id": f"resp-{index}",
                "object": "response",
                "status": "completed",
                "output": [item],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "total_tokens": 14,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 2},
                },
            }
            events = [
                {
                    "type": "response.created",
                    "response": {"id": response["id"], "status": "in_progress"},
                },
                {"type": "response.output_item.done", "output_index": 0, "item": item},
                {"type": "response.completed", "response": response},
            ]
            data = "".join("data: " + json.dumps(e) + "\n\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(
        codex_login, "CHATGPT_RESPONSES", f"http://127.0.0.1:{server.server_port}/responses"
    )
    monkeypatch.setenv("PRIVATE_OTHER_CREDENTIAL", "must-not-inherit")
    proposer = LocalCodexProposer(
        workspace=tmp_path / "native",
        model="gpt-6.1-terra",
        auth_file=auth,
        max_model_calls=1 if budget == "call_limit" else 20,
        output_tokens=7 if budget == "token_limit" else 32768,
        timeout_seconds=30,
        max_attempts=1,
        codex_executable=native_codex(),
    )
    try:
        if budget == "admitted":
            result = proposer.propose(request())
            assert result.files == {"candidate.txt": "native-checked"}
            assert result.interaction["budget_usage"] == {"model_calls": 2, "output_tokens": 8}
        else:
            with pytest.raises(ProposalRejected) as error:
                proposer.propose(request())
            assert error.value.kind == budget
            assert error.value.interaction["proposal_budget_usage"]["output_tokens"] == (
                8 if budget == "token_limit" else 4
            )
        # The tool really delivered a file; over-budget candidates still cannot
        # escape simply because proposal.json was written before final usage.
        assert (output / "proposal.json").is_file()
        assert len(records) == (1 if budget == "call_limit" else 2)
        assert private.read_text() == "never exposed"
    finally:
        if sys.platform == "linux":
            listener.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_native_auth_manager_keeps_ipc_open_until_refresh_reply(tmp_path):
    """EOF immediately after account/read can lose the async reply."""
    executable = tmp_path / "native-auth"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json,sys\n"
        "for line in sys.stdin:\n"
        " value=json.loads(line)\n"
        ' if "id" in value:\n'
        '  print(json.dumps({"id":value["id"],"result":{}}),flush=True)\n'
    )
    executable.chmod(0o700)
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "fixture"}}))
    auth.chmod(0o600)
    ChatGPTLogin(auth, codex=str(executable), timeout=2)._refresh()


def test_expired_scope_cannot_reopen_or_replay_an_allowance(rpc):
    import time

    _, bridge, client, _ = rpc
    identifier = uuid4().hex
    client._rpc("POST", "/scopes/open", {"id": identifier, "identity": bridge.identity_digest})
    with bridge.lock:
        bridge.scope["deadline"] = time.monotonic() - 1
    with pytest.raises(RuntimeError):
        client._rpc("POST", "/scopes/open", {"id": identifier, "identity": bridge.identity_digest})
    assert bridge.scope is None


def test_native_sse_without_content_type_still_requires_terminal_usage(native_upstream):
    native_upstream["content_type"] = False
    with gate() as gateway:
        gateway_call(gateway)
        assert gateway.output_tokens == 4
    native_upstream["tokens"] = None
    with gate() as gateway:
        with pytest.raises(HTTPError):
            gateway_call(gateway)
        assert gateway.provider_usage["output_tokens"] is None
        assert gateway.failure == "unverified_usage"


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Unix broker transport")
def test_unix_and_tcp_gateway_share_one_allowance(native_upstream):
    with gate(unix_socket=True) as gateway:
        path = gateway.unix_path
        assert path.stat().st_mode & 0o777 == 0o600
        connection = http.client.HTTPConnection("localhost")
        connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.sock.connect(str(path))
        payload = json.dumps({"model": "fixture", "reasoning": {"effort": "medium"}, "input": []})
        connection.request(
            "POST", "/responses", body=payload, headers={"Authorization": "Bearer " + gateway.token}
        )
        response = connection.getresponse()
        assert response.status == 200
        response.read()
        connection.close()
        with pytest.raises(HTTPError):
            gateway_call(gateway)
        assert gateway.failure == "token_limit"
        assert gateway.usage == {"model_calls": 2, "output_tokens": 8}
    assert not path.exists() and not path.parent.exists()


def test_auth_refresh_acknowledgement_cannot_accept_a_still_expired_token(tmp_path, monkeypatch):
    body = base64.urlsafe_b64encode(json.dumps({"exp": 1}).encode()).rstrip(b"=").decode()
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {"auth_mode": "chatgpt", "tokens": {"access_token": "header." + body + ".signature"}}
        )
    )
    auth.chmod(0o600)
    monkeypatch.setattr(ChatGPTLogin, "_refresh", lambda self: None)
    with pytest.raises(RuntimeError, match="still expired"):
        ChatGPTLogin(auth, codex="unused")


@pytest.mark.skipif(sys.platform != "linux" or not native_codex(), reason="Linux native boundary")
def test_failed_linux_sandbox_never_falls_back_to_native_host_execution(
    tmp_path, monkeypatch, native_upstream
):
    from alphahebe.integrations.providers import codex_linux
    from alphahebe.integrations.providers.codex_local import LocalCodexProposer

    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "fixture"}}))
    auth.chmod(0o600)
    proposer = LocalCodexProposer(
        workspace=tmp_path / "failed",
        model="fixture",
        auth_file=auth,
        codex_executable=native_codex(),
        timeout_seconds=5,
    )
    monkeypatch.setattr(
        codex_linux, "linux_command", lambda **kw: [str(kw["bwrap"]), "--invalid-hebe-test-option"]
    )
    with pytest.raises(RuntimeError, match="exited"):
        proposer.propose(request())
    status = json.loads((tmp_path / "failed/iteration-000001/status.json").read_text())
    assert status["proposal_budget_usage"]["model_calls"] == 0
    assert native_upstream["requests"] == []


@pytest.mark.parametrize("attempt", [1, 2])
def test_virtual_paths_are_replaced_once_inside_workspace_named_parent(tmp_path, attempt):
    from alphahebe.integrations.providers.codex_local import LocalCodexProposer

    proposer = object.__new__(LocalCodexProposer)
    session = tmp_path / "workspace" / "input" / "job"
    text = proposer._attempt_prompt(attempt, session)
    assert str(session / "input/request.json") in text
    assert str(session / "output") in text
    assert text.count(str(session)) == text.count(str(session / "input")) + text.count(
        str(session / "output")
    )


@pytest.mark.parametrize("tokens,accepted", [(65536, True), (65537, False)])
def test_64k_boundary_is_observed_without_truncation(native_upstream, tokens, accepted):
    native_upstream["tokens"] = tokens
    with LoginBudgetGateway(
        login=SimpleNamespace(headers=lambda: {}),
        model="fixture",
        effort="medium",
        calls=32,
        output_tokens=65536,
        timeout=2,
    ) as gateway:
        if accepted:
            gateway_call(gateway)
        else:
            with pytest.raises(HTTPError):
                gateway_call(gateway)
            assert gateway.failure == "token_limit"
        assert gateway.usage == {"model_calls": 1, "output_tokens": tokens}
        with pytest.raises(HTTPError):
            gateway_call(gateway)
        assert len(native_upstream["requests"]) == 1
        assert "max_output_tokens" not in native_upstream["requests"][0][0]
