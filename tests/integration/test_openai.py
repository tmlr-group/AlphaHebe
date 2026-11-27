"""Neutral replacement for Apollo-specific optimizer transport integration tests."""

import json
import threading
from types import SimpleNamespace

import pytest

from alphahebe.integrations.providers.openai import OpenAIMessageLLM
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMError


def response(text="candidate", reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text),
                finish_reason=reason,
            )
        ]
    )


def llm(create, **options):
    return OpenAIMessageLLM(
        base_url="http://fixture.invalid/v1",
        model="fixture-v1",
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
        **options,
    )


def test_timeout_is_capped_and_model_settings_are_explicit():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response()

    model = llm(create, request_timeout_s=10, max_tokens=100, temperature=0.2)
    assert (
        model.propose_with_timeout([{"role": "user", "content": "Q"}], timeout_s=3) == "candidate"
    )
    assert 0 < calls[0]["timeout"] <= 3
    assert calls[0]["model"] == "fixture-v1"
    assert calls[0]["max_tokens"] == 100
    assert calls[0]["temperature"] == 0.2


def test_dynamic_output_uses_shared_sampler_and_recounts_truncation():
    import httpx

    calls, counts = [], []

    def create(**kwargs):
        calls.append(kwargs)
        return (
            response("partial", "length") if len(calls) == 1 else response('{"prompt":"improved"}')
        )

    def post(*args, **kwargs):
        counts.append(kwargs["body"])
        return {"count": 100 * len(counts), "max_model_len": 262144}

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        base_url=httpx.URL("http://fixture.invalid/v1/"),
        post=post,
    )
    model = OpenAIMessageLLM(
        base_url="http://fixture.invalid/v1",
        model="fixture-v1",
        client=client,
        context_window=262144,
        output_budget="remaining_context",
        temperature=0,
        top_p=1,
        generation_seed=7,
        thinking_format="chat-template",
        enable_thinking=True,
        reasoning_effort="xhigh",
        response_format="json_object",
        max_attempts_per_round=2,
    )
    assert json.loads(model.propose([]))["prompt"] == "improved"
    assert [row["max_tokens"] for row in calls] == [262044, 261944]
    for row in calls:
        assert row["seed"] == 7 and row["temperature"] == 0 and row["top_p"] == 1
        assert "reasoning_effort" not in row
        assert row["extra_body"]["chat_template_kwargs"] == {
            "enable_thinking": True,
            "preserve_thinking": True,
            "reasoning_effort": "xhigh",
        }
    assert "reasoning_effort" not in counts[0]
    assert len(counts[1]["messages"]) > len(counts[0]["messages"])


@pytest.mark.parametrize("status,expected", [(503, 4), (429, 4), (401, 1), (400, 1)])
def test_transport_retry_budget_does_not_retry_permanent_errors(monkeypatch, status, expected):
    monkeypatch.setattr("alphahebe.integrations.providers.openai.time.sleep", lambda _: None)
    calls = []

    class ProviderError(Exception):
        status_code = status

    def create(**kwargs):
        calls.append(kwargs)
        raise ProviderError("constructed provider error")

    model = llm(create, max_transient_retries=3)
    with pytest.raises(ProviderError):
        model.propose([])
    assert len(calls) == expected


@pytest.mark.parametrize("batch", [False, True])
def test_null_outer_timeout_preserves_reflection_request_and_token_caps(batch):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response()

    model = llm(create, request_timeout_s=900, max_tokens=4096)
    if batch:
        results = model.propose_batch_observed_with_timeout([[], []], timeout_s=None)
        assert [item.text for item in results] == ["candidate", "candidate"]
    else:
        assert model.propose_observed_with_timeout([], timeout_s=None).text == "candidate"
    assert len(calls) == (2 if batch else 1)
    assert all(0 < call["timeout"] <= 900 for call in calls)
    assert all(call["max_tokens"] == 4096 for call in calls)
    assert model.run_identity["request_timeout_s"] == 900


def test_unbounded_thinking_retry_keeps_token_limits_and_separate_final_json(
    monkeypatch,
):
    clock = [0.0]
    calls = []
    monkeypatch.setattr("alphahebe.integrations.providers.openai.time.monotonic", lambda: clock[0])

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += 3600
        result = response("partial", "length") if len(calls) == 1 else response('{"prompt":"new"}')
        result.choices[0].message.reasoning_content = "analysis, not candidate content"
        return result

    model = llm(
        create,
        request_timeout_s=None,
        max_tokens=16384,
        enable_thinking=True,
        reasoning_effort="medium",
        thinking_token_budget=8192,
        thinking_format="chat-template",
        response_format="json_object",
        max_attempts_per_round=2,
        retry_max_tokens=32768,
    )
    result = model.propose_observed_with_timeout([], timeout_s=None)
    assert result.text == '{"prompt":"new"}'
    assert [call["max_tokens"] for call in calls] == [16384, 32768]
    assert all(call["timeout"] is None for call in calls)
    assert all("reasoning_effort" not in call for call in calls)
    assert all(call["response_format"] == {"type": "json_object"} for call in calls)
    assert all(
        call["extra_body"]
        == {
            "chat_template_kwargs": {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": "medium",
            },
            "thinking_token_budget": 8192,
        }
        for call in calls
    )
    assert result.backend_metadata["outcome"] == "completed"
    assert model.run_identity["request_timeout_s"] is None
    assert model.run_identity["thinking_token_budget"] == 8192
    assert model.run_identity["reasoning_effort"] == "medium"


def test_null_request_timeout_still_obeys_finite_outer_deadline(monkeypatch):
    clock = [0.0]
    calls = []
    monkeypatch.setattr("alphahebe.integrations.providers.openai.time.monotonic", lambda: clock[0])

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += 6
        return response("partial", "length")

    model = llm(
        create,
        request_timeout_s=None,
        max_tokens=4096,
        response_format="json_object",
        max_attempts_per_round=2,
        retry_max_tokens=8192,
    )
    with pytest.raises(TimeoutError, match="deadline"):
        model.propose_with_timeout([], timeout_s=10)
    assert [call["timeout"] for call in calls] == [10, 4]


def test_null_timeout_reaches_owned_http_transport(monkeypatch):
    calls = []

    def dispatch(**kwargs):
        calls.append(kwargs)
        return {
            "status": "complete",
            "result": {
                "id": "fixture",
                "object": "chat.completion",
                "created": 1,
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "candidate"},
                    }
                ],
            },
        }

    monkeypatch.setattr("alphahebe.integrations.providers.openai.request_json", dispatch)
    model = OpenAIMessageLLM(
        base_url="http://fixture.invalid/v1", model="fixture", request_timeout_s=None
    )
    assert model.propose([]) == "candidate"
    assert calls[0]["timeout"] is None
    assert model.run_identity["execution"] == "owned-http-process-v1"


def test_sdk_serializes_thinking_json_request_without_a_network_timeout():
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    calls = []

    def serve(request):
        calls.append((json.loads(request.content), request.extensions["timeout"]))
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 1,
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"prompt":"new"}',
                            "reasoning_content": "separate analysis",
                        },
                    }
                ],
            },
        )

    client = openai.OpenAI(
        base_url="http://fixture.invalid/v1",
        api_key="fixture-only",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(serve)),
    )
    model = OpenAIMessageLLM(
        base_url="http://fixture.invalid/v1",
        model="fixture",
        client=client,
        request_timeout_s=None,
        max_tokens=16384,
        thinking_token_budget=8192,
        enable_thinking=True,
        reasoning_effort="medium",
        thinking_format="chat-template",
        response_format="json_object",
    )
    try:
        assert model.propose([]) == '{"prompt":"new"}'
    finally:
        model.close()
    payload, timeout = calls[0]
    assert payload["thinking_token_budget"] == 8192
    assert payload["max_tokens"] == 16384
    assert "reasoning_effort" not in payload
    assert payload["chat_template_kwargs"] == {
        "enable_thinking": True,
        "preserve_thinking": True,
        "reasoning_effort": "medium",
    }
    assert payload["response_format"] == {"type": "json_object"}
    assert all(value is None for value in timeout.values())


def test_thinking_without_a_visible_answer_is_never_a_candidate():
    result = response(None)
    result.choices[0].message.reasoning_content = '{"prompt":"not a final answer"}'
    with pytest.raises(MessageLLMError, match="no visible text"):
        llm(lambda **_: result, enable_thinking=True).propose([])


def test_ordered_batch_proves_real_concurrency_and_records_timing():
    barrier = threading.Barrier(2)

    def create(**kwargs):
        barrier.wait(timeout=3)
        return response(kwargs["messages"][0]["content"])

    model = llm(create, max_concurrency=2)
    results = model.propose_batch_observed_with_timeout(
        [
            [{"role": "user", "content": "first"}],
            [{"role": "user", "content": "second"}],
        ],
        timeout_s=5,
    )
    assert [item.text for item in results] == ["first", "second"]
    assert len({item.request_id for item in results}) == 2
    assert model.capabilities.batch_execution == "client_concurrent"
    for item in results:
        timing = item.backend_metadata["request_timing"]
        assert timing["completed_monotonic_s"] >= timing["dispatch_started_monotonic_s"]
        assert item.backend_metadata["batch_timing"]["elapsed_s"] >= timing["service_s"]
        assert item.backend_metadata["physical_attempts"] == "UNKNOWN"


@pytest.mark.parametrize(
    ("text", "reason", "error"),
    [
        ("partial", "length", "truncated"),
        ("", "stop", "no visible text"),
        ("result", "content_filter", "stopped"),
        ("result", "tool_calls", "stopped"),
    ],
)
def test_rejects_incomplete_or_nontext_optimizer_responses(text, reason, error):
    with pytest.raises(MessageLLMError, match=error):
        llm(lambda **_: response(text, reason)).propose([])


def test_identity_binds_model_transport_and_deadline_without_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-value")
    first = llm(lambda **_: response(), max_concurrency=1, request_timeout_s=5)
    second = llm(lambda **_: response(), max_concurrency=4, request_timeout_s=10)
    assert first.run_identity != second.run_identity
    assert "private-value" not in str(first.run_identity)
    assert first.run_identity["automatic_retries"] == 0


def test_empty_batch_does_not_dispatch():
    def unreachable(**_):
        raise AssertionError("empty batch dispatched")

    assert llm(unreachable).propose_batch([]) == []


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_deadline_fails_before_dispatch(timeout):
    with pytest.raises(ValueError, match="timeout_s"):
        llm(lambda **_: response()).propose_with_timeout([], timeout_s=timeout)


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf"), "none"])
def test_invalid_request_timeout_fails_at_construction(timeout):
    with pytest.raises(ValueError, match="timeout_s"):
        llm(lambda **_: response(), request_timeout_s=timeout)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, 1024, 2048])
def test_invalid_thinking_budget_fails_at_construction(budget):
    with pytest.raises(ValueError, match="thinking_token_budget"):
        llm(lambda **_: response(), enable_thinking=True, thinking_token_budget=budget)


@pytest.mark.parametrize("enabled", [None, False])
def test_thinking_budget_requires_explicit_enabled_mode(enabled):
    with pytest.raises(ValueError, match="requires enable_thinking"):
        llm(lambda **_: response(), enable_thinking=enabled, thinking_token_budget=512)


def test_thinking_settings_cannot_silently_conflict():
    with pytest.raises(ValueError, match="conflicts"):
        llm(lambda **_: response(), enable_thinking=True, reasoning_effort="none")


@pytest.mark.parametrize("effort", [None, "low", "xhigh"])
def test_reasoning_effort_is_optional_and_recorded(effort):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response()

    model = llm(create, reasoning_effort=effort)
    assert model.propose([{"role": "user", "content": "Q"}]) == "candidate"
    if effort is None:
        assert "reasoning_effort" not in calls[0]
        assert "reasoning_effort" not in model.run_identity
    else:
        assert calls[0]["reasoning_effort"] == effort
        assert model.run_identity["reasoning_effort"] == effort


def test_json_reflection_retry_preserves_one_deadline_and_explicit_settings(
    monkeypatch,
):
    clock = [0.0]
    calls = []
    monkeypatch.setattr("alphahebe.integrations.providers.openai.time.monotonic", lambda: clock[0])

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += 1
        return response("partial", "length") if len(calls) == 1 else response('{"prompt":"new"}')

    model = llm(
        create,
        max_tokens=4096,
        request_timeout_s=900,
        response_format="json_object",
        enable_thinking=False,
        max_attempts_per_round=2,
        retry_max_tokens=8192,
    )
    result = model.propose_observed_with_timeout([], timeout_s=None)
    assert result.text == '{"prompt":"new"}'
    assert [call["max_tokens"] for call in calls] == [4096, 8192]
    assert [call["timeout"] for call in calls] == [900, 899]
    assert all(call["response_format"] == {"type": "json_object"} for call in calls)
    assert all(
        call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}} for call in calls
    )
    assert result.backend_metadata["outcome"] == "completed"
    assert len(result.backend_metadata["attempts"]) == 2


def test_exhausted_truncation_returns_observed_no_proposal_not_partial_text():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response('{"prompt":"unfinished', "length")

    result = llm(
        create,
        max_tokens=4096,
        response_format="json_object",
        max_attempts_per_round=2,
        retry_max_tokens=8192,
    ).propose_observed_with_timeout([], timeout_s=None)
    assert result.text == ""
    assert result.backend_metadata["outcome"] == "no_proposal"
    assert len(calls) == 2
    assert [item["finish_reason"] for item in result.backend_metadata["attempts"]] == [
        "length",
        "length",
    ]


def test_retry_does_not_reset_outer_deadline(monkeypatch):
    clock = [0.0]
    calls = []
    monkeypatch.setattr("alphahebe.integrations.providers.openai.time.monotonic", lambda: clock[0])

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += 6
        return response("partial", "length")

    model = llm(
        create,
        max_tokens=4096,
        request_timeout_s=900,
        response_format="json_object",
        max_attempts_per_round=2,
        retry_max_tokens=8192,
    )
    with pytest.raises(TimeoutError, match="deadline"):
        model.propose_with_timeout([], timeout_s=10)
    assert [call["timeout"] for call in calls] == [10, 4]


def test_refusal_is_not_retried_or_accepted():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        result = response("not a proposal")
        result.choices[0].message.refusal = "refused"
        return result

    model = llm(
        create,
        max_tokens=4096,
        response_format="json_object",
        max_attempts_per_round=2,
        retry_max_tokens=8192,
    )
    result = model.propose_observed_with_timeout([], timeout_s=None)
    assert result.text == ""
    assert result.backend_metadata["outcome"] == "no_proposal"
    assert result.backend_metadata["attempts"][0]["rejection_reason"] == "refusal"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"enable_thinking": 0},
        {"response_format": "unknown"},
        {"response_format": {}},
        {"max_attempts_per_round": True},
        {"max_attempts_per_round": 0},
        {"max_attempts_per_round": 2, "retry_max_tokens": 8192},
        {
            "response_format": "json_object",
            "max_attempts_per_round": 2,
            "retry_max_tokens": 1023,
        },
        {"retry_max_tokens": 8192},
    ],
)
def test_invalid_json_retry_settings_fail_before_dispatch(options):
    with pytest.raises(ValueError):
        llm(lambda **_: pytest.fail("invalid configuration dispatched"), **options)


@pytest.mark.parametrize("thinking", [None, False, True])
def test_template_thinking_uses_sdk_extra_body_and_binds_identity(thinking):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response()

    model = llm(create, enable_thinking=thinking)
    result = model.propose_observed_with_timeout([], timeout_s=2)
    assert result.backend_metadata["provider_usage"] is None
    if thinking is None:
        assert "extra_body" not in calls[0]
        assert "enable_thinking" not in model.run_identity
    else:
        assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": thinking}}
        assert model.run_identity["enable_thinking"] is thinking


@pytest.mark.parametrize("thinking", [0, 1, "false", {}, []])
def test_invalid_thinking_control_rejected_before_dispatch(thinking):
    with pytest.raises(ValueError, match="enable_thinking"):
        llm(lambda **_: pytest.fail("unexpected model call"), enable_thinking=thinking)


def test_conflicting_thinking_owners_rejected():
    with pytest.raises(ValueError, match="not both"):
        llm(lambda **_: response(), enable_thinking=False, reasoning_effort="none")


@pytest.mark.parametrize(("text", "finish"), [("", "stop"), ("partial", "length")])
def test_optional_missing_output_is_observed_without_accepting_partial_text(text, finish):
    model = llm(lambda **_: response(text, finish), allow_missing_output=True)
    result = model.propose_observed_with_timeout([], timeout_s=None)
    assert result.text == ""
    assert result.backend_metadata["outcome"] == "no_proposal"
    assert [attempt["finish_reason"] for attempt in result.backend_metadata["attempts"]] == [finish]
