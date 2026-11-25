"""External guard/scorer refusal checks; no model request is made."""

import copy
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "examples/validation/scenario7"


@pytest.fixture
def guard(tmp_path):
    cls = runpy.run_path(str(ROOT / "proxy.py"))["Guard"]
    protocol = json.loads((ROOT / "protocol.json").read_text())
    value = cls(protocol, "http://127.0.0.1:18952/v1", tmp_path / "wire.jsonl")
    value.active = "reference"
    return value


def body(guard, kind="task"):
    return {
        "model": guard.protocol["model"],
        "messages": [{"role": "user", "content": "test"}],
        "temperature": 0,
        "max_tokens": guard.protocol["limits"][kind]["max_tokens"],
        "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.parametrize(
    "change", ["thinking", "numeric-thinking", "max_tokens", "model", "temperature", "extra"]
)
def test_rejects_control_drift_before_physical_admission(guard, change):
    request = body(guard)
    if change == "thinking":
        request["chat_template_kwargs"]["enable_thinking"] = True
    if change == "numeric-thinking":
        request["chat_template_kwargs"]["enable_thinking"] = 0
    if change == "max_tokens":
        request["max_tokens"] = 65
    if change == "model":
        request["model"] = "other"
    if change == "temperature":
        request["temperature"] = False
    if change == "extra":
        request["tools"] = []
    with pytest.raises(ValueError):
        guard.admit("/reference/task/v1/chat/completions", request)
    assert guard.counts == {}
    assert not guard.journal.exists()


def test_bounds_each_recipe_and_rejects_cross_recipe_dispatch(guard):
    with pytest.raises(ValueError):
        guard.admit("/steps/task/v1/chat/completions", body(guard))
    for mode in ("reference", "steps"):
        guard.active = mode
        for kind in ("task", "reflection", "external"):
            payload = body(guard, kind)
            for _ in range(guard.protocol["limits"][kind]["calls"]):
                guard.admit(f"/{mode}/{kind}/v1/chat/completions", copy.deepcopy(payload))
            with pytest.raises(ValueError):
                guard.admit(f"/{mode}/{kind}/v1/chat/completions", payload)
    assert sum(guard.counts.values()) == 28
    assert (
        sum(
            count * guard.protocol["limits"][kind]["max_tokens"]
            for (_, kind), count in guard.counts.items()
        )
        == 9472
    )


@pytest.mark.parametrize("answer,expected", [("23", True), ("24", False), ("not sure", None)])
def test_actual_diana_scorer_keeps_invalid_distinct_from_measured_zero(answer, expected):
    pytest.importorskip("alphadiana")
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "score_worker.py")],
        input=json.dumps(
            {"task": {"id": "fixed", "problem": "11+12", "gold": "23"}, "answer": answer}
        ),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if expected is None:
        assert result.returncode != 0
        assert "unscoreable" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["score"] == float(expected)


def test_actual_proxy_forwards_once_and_preserves_failed_response(guard):
    import http.client
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit

    received = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            payload = b'{"error":"fixed fixture failure"}'
            self.send_response(503)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    guard.endpoint = urlsplit(f"http://127.0.0.1:{upstream.server_port}/v1")
    proxy = guard.server()
    threads = [threading.Thread(target=s.serve_forever) for s in (upstream, proxy)]
    for thread in threads:
        thread.start()
    try:
        client = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=5)
        request = body(guard)
        client.request("POST", "/reference/task/v1/chat/completions", json.dumps(request))
        response = client.getresponse()
        assert response.status == 503
        assert json.loads(response.read()) == {"error": "fixed fixture failure"}
        client.close()
        assert received == [request]
        events = [json.loads(line) for line in guard.journal.read_text().splitlines()]
        assert [e["status"] for e in events] == ["dispatched", "returned"]
        assert events[1]["response_status"] == 503
        assert sum(guard.counts.values()) == 1
    finally:
        for server in (proxy, upstream):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
