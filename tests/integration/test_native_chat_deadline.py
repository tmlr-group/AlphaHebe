"""Real native HTTP transports must bound trickling peers by elapsed time."""

import json
import shutil
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphahebe.integrations.providers.openai import OpenAIMessageLLM
from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


@contextmanager
def peer(mode, content="candidate", usage=None):
    calls, disconnected, stop = [], threading.Event(), threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            try:
                if mode == "headers":
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Trickle: ")
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                if mode != "complete":
                    while not stop.is_set():
                        self.wfile.write(b" ")
                        self.wfile.flush()
                        stop.wait(0.02)
                else:
                    self.wfile.write(
                        json.dumps(
                            {
                                "id": "fixture",
                                "created": 0,
                                "object": "chat.completion",
                                "model": "fixture",
                                "usage": usage,
                                "choices": [
                                    {
                                        "index": 0,
                                        "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": content},
                                    }
                                ],
                            }
                        ).encode()
                    )
            except (BrokenPipeError, ConnectionResetError):
                disconnected.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", calls, disconnected
        finally:
            stop.set()
            server.shutdown()
            thread.join(timeout=2)


def transport(kind, endpoint, tmp_path):
    if kind == "reflection":
        selected = OpenAIMessageLLM(base_url=endpoint, model="fixture", request_timeout_s=10)
        value = [{"role": "user", "content": "question"}]
    else:
        if not shutil.which("node"):
            pytest.skip("Node unavailable")
        selected = StructuredChatCodeProposer(
            workspace=tmp_path,
            base_url=endpoint,
            model="fixture",
            timeout_seconds=10,
        )
        value = ProposalRequest(
            1, "objective", {"baseline": {"candidate.ts": "export default 1;"}}, (), {}
        )
    return selected, value


def test_explicit_unbounded_request_keeps_owned_transport():
    with peer("complete") as (endpoint, calls, _):
        selected = OpenAIMessageLLM(base_url=endpoint, model="fixture", request_timeout_s=None)
        try:
            assert selected.propose([]) == "candidate"
            assert selected.run_identity["execution"] == "owned-http-process-v1"
            assert len(calls) == 1
        finally:
            selected.close()


@pytest.mark.parametrize("kind", ["reflection", "proposer"])
@pytest.mark.parametrize("mode", ["headers", "body"])
def test_trickling_peer_cannot_extend_native_outer_deadline(tmp_path, kind, mode):
    with peer(mode) as (endpoint, calls, disconnected):
        selected, value = transport(kind, endpoint, tmp_path)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            selected.propose_with_timeout(value, timeout_s=0.5)
        assert time.monotonic() - started < 1.5
        assert len(calls) == 1
        assert disconnected.wait(1.5), "HTTP worker still owns its socket after timeout"
        selected.close()
    if kind == "proposer":
        assert (
            json.loads((tmp_path / "iteration-000001/status.json").read_text())["status"]
            == "failed"
        )
        assert not (tmp_path / "iteration-000001/proposal.json").exists()


def test_native_reflection_preserves_payload_and_physical_attempt_identity():
    with peer("complete") as (endpoint, calls, _):
        selected = OpenAIMessageLLM(
            base_url=endpoint,
            model="fixture",
            max_tokens=32,
            reasoning_effort="low",
        )
        result = selected.propose_observed_with_timeout(
            [{"role": "user", "content": "question"}],
            timeout_s=5,
        )
        selected.close()
    assert result.text == "candidate"
    assert result.backend_metadata["physical_attempts"] == 1
    assert selected.run_identity["execution"] == "owned-http-process-v1"
    assert calls == [
        {
            "model": "fixture",
            "messages": [{"role": "user", "content": "question"}],
            "temperature": 0,
            "max_tokens": 32,
            "reasoning_effort": "low",
        }
    ]


@pytest.mark.parametrize("thinking", [False, True])
def test_native_reflection_delivers_template_thinking_to_actual_http_peer(thinking):
    usage = {
        "prompt_tokens": 17,
        "completion_tokens": 5,
        "total_tokens": 22,
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    with peer("complete", usage=usage) as (endpoint, calls, _):
        selected = OpenAIMessageLLM(base_url=endpoint, model="fixture", enable_thinking=thinking)
        result = selected.propose_observed_with_timeout([], timeout_s=5)
        selected.close()
    assert result.text == "candidate"
    assert calls[0]["chat_template_kwargs"] == {"enable_thinking": thinking}
    assert "extra_body" not in calls[0] and "reasoning_effort" not in calls[0]
    assert selected.run_identity["enable_thinking"] is thinking
    assert result.backend_metadata["provider_usage"]["prompt_tokens"] == 17
    assert result.backend_metadata["provider_usage"]["completion_tokens"] == 5
    assert (
        result.backend_metadata["provider_usage"]["completion_tokens_details"]["reasoning_tokens"]
        == 0
    )


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_never_dispatches_again_or_forwards_credential(status):
    from alphahebe.integrations._internal._chat_request import request_json

    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.do_GET()

        def do_GET(self):
            calls.append((self.path, self.headers.get("Authorization")))
            self.send_response(status if self.path == "/initial" else 200)
            self.send_header("Location", "/other-credential-recipient")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            record = request_json(
                url=f"http://127.0.0.1:{server.server_port}/initial",
                request={"model": "fixture"},
                credential="private-test-key",
                timeout=3,
                max_bytes=1024,
            )
        finally:
            server.shutdown()
            thread.join(timeout=2)
    assert record == {"status": "error", "message": f"Chat HTTP {status}; request rejected"}
    assert calls == [("/initial", "Bearer private-test-key")]
    assert "private-test-key" not in json.dumps(record)


def test_native_ambient_all_proxy_routes_only_the_declared_request(monkeypatch):
    from alphahebe.integrations._internal._chat_request import request_json

    for key in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(key.upper(), raising=False)
    calls = []

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as server:
        monkeypatch.setenv("ALL_PROXY", f"http://127.0.0.1:{server.server_port}")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            record = request_json(
                url="http://native-fixture.invalid/v1/chat/completions",
                request={"model": "fixture"},
                credential="",
                timeout=3,
                max_bytes=1024,
                ambient_proxy=True,
            )
        finally:
            server.shutdown()
            thread.join(timeout=2)
    assert record == {"status": "complete", "result": {}}
    assert calls == [("http://native-fixture.invalid/v1/chat/completions", {"model": "fixture"})]
