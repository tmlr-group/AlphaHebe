"""A transient tokenizer failure must not replay a paid reflection request."""

import json
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from alphahebe.integrations.providers import openai as transport
from alphahebe.integrations.providers.openai import OpenAIMessageLLM
from alphahebe.optimization.lifecycle.budget import ComputeBudget, ComputeMeter
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMError


class FixtureGateway:
    def __init__(self, tokenizer_statuses, *, elapsed=0.0, chat_status=200):
        self.tokenizer_statuses = iter(tokenizer_statuses)
        self.elapsed = elapsed
        self.chat_status = chat_status
        self.calls = []
        self.waits = []
        self.now = 100.0

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds

    def dispatch(self, *, url, request, timeout, **_):
        path = urlsplit(url).path
        self.calls.append((path, timeout, request))
        if path == "/tokenize":
            self.now += self.elapsed
            status = next(self.tokenizer_statuses)
            if status == 200:
                return {"status": "complete", "result": {"count": 90_000, "max_model_len": 131072}}
        elif path == "/v1/chat/completions":
            status = self.chat_status
            if status == 200:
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
        else:
            pytest.fail(f"unexpected endpoint: {path}")
        return {"status": "failed", "message": f"Chat HTTP {status}"}

    def llm(self, monkeypatch):
        monkeypatch.setattr(transport, "request_json", self.dispatch)
        monkeypatch.setattr(
            transport, "time", SimpleNamespace(monotonic=lambda: self.now, sleep=self.sleep)
        )
        return transport.OpenAIMessageLLM(
            base_url="http://fixture.invalid/v1",
            model="fixture",
            context_window=131072,
            output_budget="remaining_context",
            request_timeout_s=None,
            max_transient_retries=0,
        )


def test_tokenizer_502_then_one_reflection_preserves_context_and_deadline(monkeypatch):
    gateway = FixtureGateway([502, 200])
    model = gateway.llm(monkeypatch)
    assert (
        model.propose_with_timeout([{"role": "user", "content": "reflect"}], timeout_s=10)
        == "candidate"
    )
    first, second, reflection = gateway.calls
    assert first[0] == second[0] == "/tokenize"
    assert first[2] == second[2]
    assert reflection[0] == "/v1/chat/completions"
    assert reflection[2]["max_tokens"] == 131072 - 90_000
    assert [call[1] for call in gateway.calls] == [10, 9, 9]
    assert gateway.waits == [1]


@pytest.mark.parametrize("status", [400, 401])
def test_tokenizer_permanent_errors_do_not_retry_or_generate(monkeypatch, status):
    gateway = FixtureGateway([status])
    with pytest.raises(MessageLLMError, match=f"HTTP {status}"):
        gateway.llm(monkeypatch).propose([])
    assert [call[0] for call in gateway.calls] == ["/tokenize"]
    assert not gateway.waits


def test_tokenizer_exhausts_after_three_attempts_without_generation(monkeypatch):
    gateway = FixtureGateway([502, 502, 502])
    with pytest.raises(MessageLLMError, match="HTTP 502"):
        gateway.llm(monkeypatch).propose([])
    assert [call[0] for call in gateway.calls] == ["/tokenize"] * 3
    assert gateway.waits == [1, 2]


def test_tokenizer_backoff_uses_time_left_after_failed_request(monkeypatch):
    gateway = FixtureGateway([502], elapsed=0.6)
    with pytest.raises(TimeoutError, match="deadline"):
        gateway.llm(monkeypatch).propose_with_timeout([], timeout_s=1.2)
    assert [call[0] for call in gateway.calls] == ["/tokenize"]
    assert not gateway.waits


def test_successful_tokenizer_retry_does_not_enable_generation_retries(monkeypatch):
    gateway = FixtureGateway([502, 200], chat_status=502)
    with pytest.raises(MessageLLMError, match="HTTP 502"):
        gateway.llm(monkeypatch).propose([])
    assert [call[0] for call in gateway.calls] == ["/tokenize", "/tokenize", "/v1/chat/completions"]


def test_reflection_without_deadline_retries_length_with_remaining_context(monkeypatch):
    pytest.importorskip("openai")
    config = {
        "budget": {"wall_time_s": None},
        "reflection": {
            "model": "fixture-model",
            "temperature": 1,
            "top_p": 0.95,
            "generation_seed": 0,
            "reasoning_effort": "medium",
            "enable_thinking": True,
            "thinking_format": "chat-template",
            "context_window": 131072,
            "output_budget": "remaining_context",
            "response_format": "json_object",
            "max_attempts_per_round": 2,
            "request_timeout_s": None,
        },
    }

    clock = [0.0]
    calls = []

    def request(**kwargs):
        calls.append(kwargs)
        if kwargs["url"].endswith("/tokenize"):
            return {
                "status": "complete",
                "result": {"count": 4096, "max_model_len": 262144},
            }
        # An individual request outlives both historical timeout defaults.
        clock[0] += 3600
        number = len(calls) // 2
        return {
            "status": "complete",
            "result": {
                "id": f"fixture-{number}",
                "object": "chat.completion",
                "created": 1,
                "model": "fixture-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length" if number == 1 else "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"prompt":' if number == 1 else '{"prompt":"improved"}',
                        },
                    }
                ],
            },
        }

    monkeypatch.setattr("alphahebe.integrations.providers.openai.request_json", request)
    monkeypatch.setattr(
        "alphahebe.integrations.providers.openai.time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    budget = ComputeMeter(ComputeBudget.from_config(config["budget"]), now=lambda: clock[0])
    options = {**config["reflection"], "base_url": "http://fixture.invalid/v1"}
    llm = OpenAIMessageLLM(**options)
    observed = llm.propose_observed_with_timeout(
        [{"role": "user", "content": "Revise using public evidence."}],
        timeout_s=budget.remaining_wall_time_s(),
    )

    assert json.loads(observed.text) == {"prompt": "improved"}
    assert clock[0] == 7200 and budget.remaining_wall_time_s() is None
    assert [row["url"] for row in calls] == [
        "http://fixture.invalid/tokenize",
        "http://fixture.invalid/v1/chat/completions",
    ] * 2
    assert all(row["timeout"] is None for row in calls)
    for row in calls:
        payload = row["request"]
        assert payload["model"] == "fixture-model"
        assert payload["chat_template_kwargs"] == {
            "enable_thinking": True,
            "preserve_thinking": True,
            "reasoning_effort": "medium",
        }
        assert "reasoning_effort" not in payload and "thinking_token_budget" not in payload
    for row in calls[1::2]:
        payload = row["request"]
        assert payload["temperature"] == 1 and payload["top_p"] == 0.95
        assert payload["seed"] == 0
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["max_tokens"] == 131072 - 4096
