"""Neutral replacement for Apollo-specific optimizer transport integration tests."""

import threading
from types import SimpleNamespace

import pytest

from alphahebe.integrations.openai import OpenAIMessageLLM
from alphahebe.search.sampling import MessageLLMError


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


def test_ordered_batch_proves_real_concurrency_and_records_timing():
    barrier = threading.Barrier(2)

    def create(**kwargs):
        barrier.wait(timeout=3)
        return response(kwargs["messages"][0]["content"])

    model = llm(create, max_concurrency=2)
    results = model.propose_batch_observed_with_timeout(
        [[{"role": "user", "content": "first"}], [{"role": "user", "content": "second"}]],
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
