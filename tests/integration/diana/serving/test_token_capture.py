"""Constructed protocol fixtures; the real OpenCode/GPU test is a separate example."""

import copy
import json
import socket
import threading
from types import SimpleNamespace

import httpx
import pytest

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.serving.token_capture import (
    NativeCapture,
    TokenCaptureEndpoint,
    completion_sse,
)
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TrainingBatch,
    TrainingSample,
)


@pytest.fixture
def capture():
    plan = SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 1, 4, 0.5, 3
    )
    return NativeCapture(plan, "task", 0, "bound-model", 3)


def request():
    return {
        "model": "bound-model",
        "messages": [{"role": "user", "content": "run a tool"}],
        "stream": True,
    }


def response(*, tool=True):
    message = {"role": "assistant", "content": None if tool else "42"}
    if tool:
        message["tool_calls"] = [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"echo 42"}'},
            }
        ]
    return {
        "id": "completion",
        "created": 1,
        "model": "bound-model",
        "prompt_token_ids": [1, 2],
        "choices": [
            {
                "index": 0,
                "message": message,
                "token_ids": [3, 4],
                "finish_reason": "tool_calls" if tool else "stop",
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }


def next_request(first, result):
    value = copy.deepcopy(first)
    value["messages"] += [
        result["choices"][0]["message"],
        {"role": "tool", "tool_call_id": "call-1", "content": "42"},
    ]
    return value


def test_native_tool_tokens_and_environment_context(capture):
    first, result = request(), response()
    payload = capture.prepare(first)
    assert payload["return_token_ids"] and payload["stream"] is False
    assert payload["temperature"] == 0.5 and payload["max_tokens"] == 4
    capture.record(payload, result)
    second = capture.prepare(next_request(first, result))
    final = response(tool=False)
    final["prompt_token_ids"] = [1, 2, 3, 4, 9, 8]
    final["usage"]["prompt_tokens"] = 6
    capture.record(second, final)
    turns = capture.finish()
    assert len(turns) == 2
    assert turns[0].response_token_ids == (3, 4)
    assert turns[1].prompt_token_ids[-2:] == (9, 8)
    assert all(turn.behavior_log_probs is None for turn in turns)
    batch = TrainingBatch(
        capture.plan, (TrainingSample("round", "task", 0, capture.plan.policy, turns, 1.0, True),)
    )
    batch.validate_for("sft")
    with pytest.raises(ValueError):
        batch.validate_for("grpo")


@pytest.mark.parametrize(
    "change",
    ["missing_ids", "length", "usage", "model", "cardinality", "tool_finish", "negative_id"],
)
def test_invalid_native_response_rejected(capture, change):
    result = response()
    if change == "missing_ids":
        result.pop("prompt_token_ids")
    elif change == "length":
        result["choices"][0]["finish_reason"] = "length"
    elif change == "usage":
        result["usage"]["completion_tokens"] = 9
    elif change == "model":
        result["model"] = "wrong"
    elif change == "cardinality":
        result["choices"].append(copy.deepcopy(result["choices"][0]))
    elif change == "tool_finish":
        result["choices"][0]["finish_reason"] = "stop"
    else:
        result["choices"][0]["token_ids"] = [-1, 3]
    with pytest.raises(ValueError):
        capture.record(capture.prepare(request()), result)


@pytest.mark.parametrize("change", ["reset", "missing_result", "wrong_id", "changed_call"])
def test_tool_linkage_fails_closed(capture, change):
    first, result = request(), response()
    capture.record(capture.prepare(first), result)
    second = next_request(first, result)
    if change == "reset":
        second["messages"][0]["content"] = "new task"
    elif change == "missing_result":
        second["messages"].pop()
    elif change == "wrong_id":
        second["messages"][-1]["tool_call_id"] = "wrong"
    else:
        second["messages"][1]["tool_calls"][0]["function"]["arguments"] = "{}"
    with pytest.raises(ValueError):
        capture.prepare(second)


def test_no_completion_after_failure_or_terminal_answer(capture):
    with pytest.raises(ValueError, match="complete"):
        capture.finish()
    capture.record(capture.prepare(request()), response(tool=False))
    with pytest.raises(ValueError, match="terminal"):
        capture.prepare(request())
    capture.failed = True
    with pytest.raises(ValueError, match="complete"):
        capture.finish()


@pytest.mark.parametrize(
    "logprobs", [None, [], [-0.5], [float("nan"), -0.5], [True, -0.5], [0.1, -0.5]]
)
def test_on_policy_capture_rejects_absent_or_invalid_native_likelihoods(capture, logprobs):
    capture.require_logprobs = True
    result = response(tool=False)
    result["choices"][0]["native_log_probs"] = logprobs
    with pytest.raises(ValueError):
        capture.record(capture.prepare(request()), result)
    assert capture.calls == [] and capture.turns == []


def test_on_policy_capture_preserves_likelihoods_for_every_tool_and_answer_token(capture):
    capture.require_logprobs = True
    first, result = request(), response()
    result["choices"][0]["native_log_probs"] = [-0.2, -0.4]
    capture.record(capture.prepare(first), result)
    final = response(tool=False)
    final["choices"][0]["native_log_probs"] = [-0.6, -0.8]
    capture.record(capture.prepare(next_request(first, result)), final)
    assert [turn.behavior_log_probs for turn in capture.finish()] == [(-0.2, -0.4), (-0.6, -0.8)]


def test_tool_argument_json_whitespace_is_not_a_mutation(capture):
    first, result = request(), response()
    capture.record(capture.prepare(first), result)
    second = next_request(first, result)
    second["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{ "command": "echo 42" }'
    capture.prepare(second)


def test_call_budget_and_unknown_sampling_controls(capture):
    capture.max_calls = 0
    with pytest.raises(ValueError, match="budget"):
        capture.prepare(request())
    capture.max_calls = 3
    with pytest.raises(ValueError, match="unsupported"):
        capture.prepare({**request(), "stop": ["magic"]})
    with pytest.raises(ValueError, match="filtering"):
        capture.prepare({**request(), "parallel_tool_calls": False})


def test_sse_preserves_tool_arguments_without_mutating_native_response():
    result = response()
    before = copy.deepcopy(result)
    frames = completion_sse(result).decode().split("\n\n")
    first = json.loads(frames[0].removeprefix("data: "))
    tool = first["choices"][0]["delta"]["tool_calls"][0]
    assert tool["index"] == 0 and tool["function"]["arguments"] == '{"command":"echo 42"}'
    assert "data: [DONE]" in frames
    assert result == before


@pytest.mark.parametrize("native_ids", [True, False])
def test_actual_http_boundary_captures_native_ids_or_poisoned_failure(capture, native_ids):
    backend = SimpleNamespace(url="http://backend.test", key="fixture-only")
    endpoint = TokenCaptureEndpoint(backend, capture, 2)
    endpoint.client.close()
    observed = []

    def upstream(incoming):
        observed.append(json.loads(incoming.content))
        result = response(tool=False)
        if not native_ids:
            result.pop("prompt_token_ids")
        return httpx.Response(200, json=result)

    endpoint.client = httpx.Client(transport=httpx.MockTransport(upstream))
    with endpoint, httpx.Client(trust_env=False, timeout=3) as client:
        denied = client.post(endpoint.url + "/v1/chat/completions", json=request())
        assert denied.status_code == 403 and not observed
        result = client.post(
            endpoint.url + "/v1/chat/completions",
            json=request(),
            headers={"Authorization": "Bearer " + endpoint.key},
        )
        if native_ids:
            assert result.status_code == 200
            assert "data: [DONE]" in result.text
            assert capture.finish()[0].response_token_ids == (3, 4)
        else:
            assert result.status_code == 502
            with pytest.raises(ValueError, match="complete"):
                capture.finish()
    assert observed[0]["return_token_ids"] is True
    assert observed[0]["stream"] is False
    assert not endpoint.thread.is_alive()


def test_failed_start_closes_the_bound_listener_and_http_client(capture, monkeypatch):
    endpoint = TokenCaptureEndpoint(SimpleNamespace(url="http://unused", key="fixture"), capture, 2)

    def fail():
        raise RuntimeError("could not start the serving thread")

    monkeypatch.setattr(endpoint.thread, "start", fail)
    with pytest.raises(RuntimeError, match="could not start the serving thread"):
        with endpoint:
            pytest.fail("startup should have failed")
    assert endpoint.server.socket.fileno() == -1
    assert endpoint.client.is_closed


@pytest.mark.parametrize("partial_request", [b"", b"POST /v1/chat/completions HTTP/1.1\r\n"])
def test_idle_or_incomplete_headers_cannot_block_endpoint_cleanup(capture, partial_request):
    endpoint = TokenCaptureEndpoint(
        SimpleNamespace(url="http://unused", key="unused"), capture, 0.1
    )
    accepted = threading.Event()
    original_accept = endpoint.server.get_request

    def accept():
        connection = original_accept()
        accepted.set()
        return connection

    endpoint.server.get_request = accept
    endpoint.__enter__()
    connection = socket.create_connection(endpoint.server.server_address, timeout=2)
    closer = threading.Thread(target=endpoint.__exit__)
    try:
        if partial_request:
            connection.sendall(partial_request)
        assert accepted.wait(2)
        closer.start()
        closer.join(timeout=2)
        blocked = closer.is_alive()
    finally:
        connection.close()
        if closer.ident is None:
            closer.start()
        closer.join(timeout=3)
    assert not blocked, "Unfinished HTTP headers held endpoint teardown indefinitely"
    assert not endpoint.thread.is_alive()
