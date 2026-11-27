"""Check the matched GEPA recipe at the reflection transport boundary."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.integrations.providers.openai import OpenAIMessageLLM
from alphahebe.optimization.lifecycle.budget import ComputeBudget, ComputeMeter


def test_matched_reflection_sends_shared_sampling_and_no_deadline(monkeypatch):
    pytest.importorskip("openai")
    recipe = (
        Path(__file__).resolve().parents[4]
        / "examples/text_opt_methods/harness_optimization/ale/ale_matched.json"
    )
    config = json.loads(recipe.read_text())["gepa"]
    assert config["reflection"]["request_timeout_s"] is None
    assert config["budget"]["wall_time_s"] is None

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
                "model": "qwen3.8-27b-fp8",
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
        assert payload["model"] == "qwen3.8-27b-fp8"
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
