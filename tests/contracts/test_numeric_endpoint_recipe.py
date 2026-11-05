"""Constructed HTTP/oracle checks; these never claim actual Pi/model acceptance."""

from __future__ import annotations

import copy
import http.client
import http.server
import importlib.util
import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/validate_numeric_endpoint.py"
spec = importlib.util.spec_from_file_location("numeric_endpoint_recipe", SCRIPT)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def request():
    return {
        "model": "test-alias",
        "stream": True,
        "max_tokens": 1024,
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "messages": [],
    }


@pytest.mark.parametrize(
    "patch",
    [
        {"model": "other"},
        {"max_tokens": 1025},
        {"max_tokens": True},
        {"max_completion_tokens": 1024},
        {"max_output_tokens": 3},
        {"stream": False},
        {"temperature": 1},
        {"top_p": 0.9},
        {"seed": 1},
        {"n": 2},
        {"chat_template_kwargs": {"enable_thinking": True}},
    ],
)
def test_request_rejects_unadmitted_shape(patch):
    with pytest.raises(ValueError):
        recipe.validate_request({**request(), **patch}, "test-alias")


def test_alternate_output_budget_has_same_limit():
    body = request()
    body["max_completion_tokens"] = body.pop("max_tokens")
    assert recipe.validate_request(body, "test-alias") == body


@contextmanager
def upstream(payload=b"data: {}\n\ndata: [DONE]\n\n", *, trickle=False):
    observed = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            observed.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                if trickle:
                    for _ in range(100):
                        self.wfile.write(b"x")
                        self.wfile.flush()
                        time.sleep(0.02)
                else:
                    self.wfile.write(payload)
            except (OSError, ValueError):
                pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, observed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)
        assert not thread.is_alive()


@contextmanager
def gate(tmp_path, port, *, cap=1, seconds=1, deadline=None):
    report = {"requests": [], "gate_errors": []}
    handler = recipe.build_gate(
        report,
        tmp_path,
        "test-alias",
        cap,
        lambda: None,
        port,
        request_seconds=seconds,
        deadline=deadline,
    )
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, report, handler
    finally:
        started = time.monotonic()
        handler.cancel()
        server.shutdown()
        server.server_close()
        thread.join(2)
        assert not thread.is_alive()
        assert time.monotonic() - started < 2


def post(port, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body or request()),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def test_real_socket_stream_evidence_and_request_cap(tmp_path):
    with upstream() as (port, seen), gate(tmp_path, port) as (front, report, _):
        status, raw = post(front)
        assert status == 200 and raw.endswith(b"data: [DONE]\n\n")
        assert post(front)[0] == 429
        assert len(seen) == len(report["requests"]) == 1
        assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert report["requests"][0]["response_sha256"] == recipe.digest(
            tmp_path / "response-0.sse"
        )
        assert report["gate_errors"] == ["frozen request limit exceeded"]


@pytest.mark.parametrize("payload", [b"data: {}\n\n", b"x" * (4 * 1024 * 1024 + 1)])
def test_missing_terminal_or_oversize_response_is_failed_evidence(tmp_path, payload):
    with upstream(payload) as (port, _), gate(tmp_path, port) as (front, report, _):
        post(front)
        assert report["gate_errors"]
        assert "response_sha256" not in report["requests"][0]


def test_idle_partial_headers_can_be_cancelled_without_client_close(tmp_path):
    client = None
    try:
        with gate(tmp_path, 1, seconds=10) as (front, report, _):
            client = socket.create_connection(("127.0.0.1", front))
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\n")
            time.sleep(0.05)
        assert not report["requests"]
    finally:
        if client is not None:
            client.close()


def test_trickle_cannot_extend_absolute_campaign_deadline(tmp_path):
    with upstream(trickle=True) as (port, _):
        started = time.monotonic()
        with gate(tmp_path, port, seconds=5, deadline=started + 0.15) as (front, report, _):
            post(front)
            assert time.monotonic() - started < 1
            assert "absolute request deadline exceeded" in report["gate_errors"]


def admission():
    return {
        "schema": "alpha.original-fp8-runtime.v1",
        "status": "passed",
        "service_live": True,
        "non_thinking": True,
        "api_base": "http://127.0.0.1:19642/v1",
        "model": "alpha-qwen-original-fp8",
        "revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
        "context_window": 8192,
        "weight_quantization": "fp8",
        "activation_dtype": "bfloat16",
        "execution_path": "marlin-w8a16",
        "tensor_parallel_size": 2,
        "gpu_uuids": [
            "GPU-3d4dff07-03fb-36e1-d48f-8bcaa7c065f2",
            "GPU-463cf004-ec82-bec3-f2ba-6ebc95c76ea3",
        ],
        "snapshot_inventory_sha256": "a" * 64,
        "inference_lock_sha256": "b" * 64,
        "runtime_versions": {"distributions": {"vllm": "0.19.1"}},
        "probes": {"fixture_only": True},
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("api_base", "http://remote/v1"),
        ("status", "candidate"),
        ("weight_quantization", "bf16"),
        ("revision", "other"),
        ("execution_path", "unknown"),
        ("context_window", 32768),
        ("service_live", False),
        ("non_thinking", False),
        ("runtime_versions", {"vllm": "0.19.1"}),
    ],
)
def test_runtime_admission_refuses_changed_profile(key, value):
    receipt = admission()
    recipe.validate_admission(receipt)
    receipt[key] = value
    with pytest.raises(ValueError):
        recipe.validate_admission(receipt)


def test_hash_bound_receipt_refuses_drift(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(admission()))
    old = recipe.digest(path)
    recipe.read_bound(path, old)
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        recipe.read_bound(path, old)


@pytest.mark.parametrize(
    "state,ticks,accepted", [("S", 123, True), ("S", 124, False), ("Z", 123, False)]
)
def test_live_service_identity_rejects_reused_pid_and_zombie(monkeypatch, state, ticks, accepted):
    fields = [state] + ["0"] * 18 + [str(ticks)]
    monkeypatch.setattr(Path, "read_text", lambda self: "42 (service (worker)) " + " ".join(fields))
    receipt = {"server_pid": 42, "server_start_ticks": 123}
    if accepted:
        recipe.check_live_runtime(receipt)
    else:
        with pytest.raises(ValueError, match="same live process"):
            recipe.check_live_runtime(receipt)


@pytest.mark.parametrize("x", [0, 1, 2, 3, 4, 0.5])
def test_independent_numeric_oracle_accepts_retention_without_inventing_optimum(x):
    report = {
        "loaded_configuration": {"config": {"x": x}},
        "receipt": {
            "publication": {
                "parent": {"result": {"score": 14}},
                "selected": {"result": {"score": 10 + (x - 2) ** 2}},
            },
            "usage": {"target_measurements": 9, "optimizer_calls": 1, "training_steps": 0},
        },
    }
    observed = recipe.check_publication(report)
    assert observed["improved"] == (0 < x < 4)
    tampered = copy.deepcopy(report)
    tampered["receipt"]["publication"]["selected"]["result"]["score"] = 0
    with pytest.raises(ValueError, match="oracle"):
        recipe.check_publication(tampered)


def test_sdk_inventory_refuses_external_dependency_symlink(tmp_path):
    root = tmp_path / "sdk"
    root.mkdir()
    target = tmp_path / "outside.json"
    target.write_text("{}")
    (root / "outside.json").symlink_to(target)
    with pytest.raises(ValueError, match="escapes"):
        recipe.sdk_inventory(root)
