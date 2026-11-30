"""Enforce shared proposal limits across real HTTP requests and delivery retries."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from alphahebe.integrations.providers.codex import CodexProposer
from alphahebe.integrations.providers.codex_budget import ProposalBudgetGateway
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


@pytest.fixture
def upstream():
    state = {"requests": [], "usage": {"output_tokens": 4}}

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((value, self.headers.get("Authorization")))
            body = (
                "data: "
                + json.dumps({"type": "response.completed", "response": {"usage": state["usage"]}})
                + "\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def call(gateway, data=b'{"stream": true}', path="/responses"):
    with urlopen(
        Request(gateway.url + path, data=data, headers={"Content-Type": "application/json"}),
        timeout=2,
    ) as response:
        return response.read()


def test_shared_output_allowance_and_call_cap(upstream):
    url, state = upstream
    with ProposalBudgetGateway(url, calls=2, output_tokens=10, timeout=2) as gateway:
        call(gateway)
        call(gateway)
        with pytest.raises(HTTPError) as error:
            call(gateway)
        assert error.value.code == 429
        assert [r[0]["max_output_tokens"] for r in state["requests"]] == [10, 6]
        assert gateway.usage == {"model_calls": 2, "output_tokens": 8}


@pytest.mark.parametrize("usage,charged", [(None, 10), ({"output_tokens": 11}, 11)])
def test_unverified_or_over_budget_usage_fails_closed(upstream, usage, charged):
    url, state = upstream
    state["usage"] = usage
    with ProposalBudgetGateway(url, calls=20, output_tokens=10, timeout=2) as gateway:
        with pytest.raises(HTTPError) as error:
            call(gateway)
        assert error.value.code == 502
        assert gateway.usage == {"model_calls": 1, "output_tokens": charged}
        with pytest.raises(HTTPError) as error:
            call(gateway)
        assert error.value.code == 429
        assert len(state["requests"]) == 1


def test_invalid_requests_do_not_consume_the_allowance(upstream):
    url, state = upstream
    with ProposalBudgetGateway(url, calls=1, output_tokens=10, timeout=2) as gateway:
        for body in (b"[]", b"null", b'{"max_output_tokens": false}', b"invalid"):
            with pytest.raises(HTTPError) as error:
                call(gateway, body)
            assert error.value.code == 400
        assert gateway.usage == {"model_calls": 0, "output_tokens": 0}
        assert state["requests"] == []


def test_delivery_retries_share_budget_and_hide_upstream_key(upstream, tmp_path, monkeypatch):
    url, state = upstream
    proposer = object.__new__(CodexProposer)
    proposer.workspace = tmp_path / "sessions"
    proposer.api_key_env = "PROPOSER_KEY"
    proposer.proxy_env = None
    proposer.base_url = url
    proposer.timeout = 10
    proposer.max_attempts = 2
    proposer.attempt_timeout = None
    proposer.identity = {"provider": "fixture"}
    proposer.max_model_calls = 2
    proposer.output_tokens = 10
    monkeypatch.setenv("PROPOSER_KEY", "upstream-test-key")
    script = """import json, os, pathlib, sys
from urllib.request import Request, urlopen
output = pathlib.Path(sys.argv[1])
assert os.environ['PROPOSER_KEY'] == 'hebe-proposal-budget'
with urlopen(Request(sys.argv[2] + '/responses', data=b'{}', headers={
    'Authorization': 'Bearer ' + os.environ['PROPOSER_KEY']})) as response:
    response.read()
marker = output / 'partial'
if not marker.exists():
    marker.write_text('first attempt used budget')
else:
    (output / 'proposal.json').write_text(json.dumps({
        'parent': 'baseline', 'files': {'candidate.txt': 'checked'}, 'rationale': 'delivered'}))
"""
    monkeypatch.setattr(
        proposer,
        "command",
        lambda inputs, output, *, base_url: [sys.executable, "-c", script, str(output), base_url],
    )
    proposal = proposer.propose(ProposalRequest(1, "x", {}, (), {}))
    assert proposal.interaction["attempts"] == 2
    assert proposal.interaction["budget_usage"] == {"model_calls": 2, "output_tokens": 8}
    assert [r[0]["max_output_tokens"] for r in state["requests"]] == [10, 6]
    assert all(r[1] == "Bearer upstream-test-key" for r in state["requests"])
    assert "upstream-test-key" not in str(proposal.interaction)


def test_context_and_complete_budget_validation():
    options = dict(
        model="model",
        base_url="https://example.com",
        api_key_env="KEY",
        max_model_calls=20,
        output_tokens=32768,
    )
    CodexProposer.validate_options(**options)
    with pytest.raises(ValueError, match="call and output limits together"):
        CodexProposer.validate_options(**{**options, "output_tokens": None})
    with pytest.raises(ValueError, match="positive integer"):
        CodexProposer.validate_options(**{**options, "compact_at": True})
    options.update(context_window=131072, compact_at=98304)
    CodexProposer.validate_options(**options)
    with pytest.raises(ValueError, match="leave room"):
        CodexProposer.validate_options(**{**options, "compact_at": 120000})


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"context_window": 131072},
        {"compact_at": 98304},
        {"context_window": 131072, "compact_at": 98304},
    ],
)
def test_native_context_defaults_with_enforced_proposal_budget(tmp_path, monkeypatch, overrides):
    from alphahebe.integrations.providers import codex

    monkeypatch.setattr(codex.shutil, "which", lambda name: f"/opt/fixture/bin/{name}")
    monkeypatch.setattr(
        codex.subprocess, "check_output", lambda *args, **kwargs: "codex-cli 0.171.0"
    )
    proposer = CodexProposer(
        workspace=tmp_path,
        model="gpt-6.1-terra",
        base_url="https://provider.example/v1",
        api_key_env="PROPOSER_KEY",
        max_model_calls=20,
        output_tokens=32768,
        **overrides,
    )
    command = proposer.command(tmp_path / "inputs", tmp_path / "outputs")
    settings = {
        command[i + 1].split("=", 1)[0]: json.loads(command[i + 1].split("=", 1)[1])
        for i, arg in enumerate(command)
        if arg == "-c"
    }
    for option, native in (
        ("context_window", "model_context_window"),
        ("compact_at", "model_auto_compact_token_limit"),
    ):
        if option in overrides:
            assert settings[native] == overrides[option]
        else:
            assert native not in settings
        assert proposer.identity["budget"][option] == overrides.get(option)
    assert settings["model_reasoning_effort"] == "medium"
    assert proposer.identity["budget"]["max_model_calls"] == 20
    assert proposer.identity["budget"]["output_tokens"] == 32768


def test_reflection_operations_share_one_candidate_scope(upstream, tmp_path, monkeypatch):
    from itertools import count

    from alphahebe.integrations.providers.codex_reflection import CodexReflectionLLM

    url, state = upstream
    proposer = object.__new__(CodexProposer)
    proposer.workspace = tmp_path / "reflections"
    proposer.api_key_env = "PROPOSER_KEY"
    proposer.proxy_env = None
    proposer.base_url = url
    proposer.timeout = 10
    proposer.max_attempts = 1
    proposer.attempt_timeout = None
    proposer.identity = {"provider": "fixture"}
    proposer.max_model_calls = 2
    proposer.output_tokens = 10
    monkeypatch.setenv("PROPOSER_KEY", "upstream-test-key")
    script = """import json, pathlib, sys
from urllib.request import Request, urlopen
with urlopen(Request(sys.argv[2] + '/responses', data=b'{}')) as response:
    response.read()
(pathlib.Path(sys.argv[1]) / 'proposal.json').write_text(json.dumps({
    'parent': 'baseline', 'files': {'candidate.txt': '{"edit": "checked"}'},
    'rationale': 'delivered'}))
"""
    monkeypatch.setattr(
        proposer,
        "command",
        lambda inputs, output, *, base_url: [sys.executable, "-c", script, str(output), base_url],
    )
    reflection = object.__new__(CodexReflectionLLM)
    reflection.proposer, reflection.calls = proposer, count(1)
    with reflection.proposal_scope():
        first = reflection.propose_observed_with_timeout([], timeout_s=10)
        second = reflection.propose_observed_with_timeout([], timeout_s=10)
        assert first.text == second.text == '{"edit": "checked"}'
        assert (
            first.backend_metadata["budget_usage"]
            == second.backend_metadata["budget_usage"]
            == {"model_calls": 1, "output_tokens": 4}
        )
        assert second.backend_metadata["proposal_budget_usage"] == {
            "model_calls": 2,
            "output_tokens": 8,
        }
        with pytest.raises(RuntimeError, match="Codex proposer failed"):
            reflection.propose([])
    assert len(state["requests"]) == 2
