"""Opt-in real Qwen checks; no constructed model responses or training claims.

Set ALPHAHEBE_QWEN_BASE_URL, ALPHAHEBE_QWEN_MODEL and
ALPHAHEBE_QWEN_CHECKPOINT to an owned local service and its exact checkpoint.
The service must return native token IDs and use the qwen3_coder tool parser.
"""

import copy
import json
import math
import os

import pytest

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


@pytest.fixture
def qwen():
    names = ("ALPHAHEBE_QWEN_BASE_URL", "ALPHAHEBE_QWEN_MODEL", "ALPHAHEBE_QWEN_CHECKPOINT")
    values = [os.environ.get(name) for name in names]
    if not any(values):
        pytest.skip("Opt-in real Qwen endpoint/checkpoint not configured")
    if not all(values):
        pytest.fail("Configure all three ALPHAHEBE_QWEN endpoint/model/checkpoint variables")
    return values


def test_real_qwen_structured_proposal(qwen, tmp_path):
    base_url, model, _ = qwen
    proposer = StructuredChatCodeProposer(
        workspace=tmp_path,
        base_url=base_url,
        model=model,
        api_key_env="ALPHAHEBE_QWEN_API_KEY",
        max_tokens=2048,
        timeout_seconds=180,
        enable_thinking=False,
    )
    proposal = proposer.propose(
        ProposalRequest(
            iteration=1,
            objective="Make this generic clamp helper reject nonfinite inputs and reversed bounds. "
            "Preserve its exported function name and signature.",
            population={
                "baseline": {
                    "candidate.ts": "export function clamp(value: number, low: number, "
                    "high: number): number {"
                    " return Math.max(low, Math.min(high, value)); }"
                }
            },
            observations=(),
            frontier={},
        )
    )
    assert proposal.parent == "baseline"
    assert set(proposal.files) == {"candidate.ts"}
    assert proposal.interaction["checks"][0]["returncode"] == 0
    attempts = json.loads((tmp_path / "iteration-000001/attempts.json").read_text())
    assert attempts[-1]["choices"][0]["finish_reason"] == "stop"
    assert attempts[-1]["usage"]["completion_tokens"] > 0


def test_real_qwen_tool_loop_token_and_template_parity(qwen, tmp_path):
    from openai import OpenAI
    from transformers import AutoTokenizer

    from alphahebe.integrations.diana._internal.native_tokens import prompt_token_ids

    base_url, model, checkpoint = qwen
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    messages = [
        {
            "role": "user",
            "content": "Use the sum tool exactly once for 17 + 25, "
            "then return the result as a single integer.",
        }
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "sum",
                "description": "Add two integers.",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            },
        }
    ]
    with OpenAI(
        base_url=base_url,
        api_key=os.environ.get("ALPHAHEBE_QWEN_API_KEY") or "EMPTY",
        max_retries=0,
        timeout=120,
    ) as client:
        for index in range(2):
            request = dict(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=1.0,
                top_p=1.0,
                max_tokens=256,
                seed=23,
                logprobs=True,
                top_logprobs=0,
                extra_body={
                    "top_k": -1,
                    "return_token_ids": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            response = client.chat.completions.create(**request).model_dump(mode="json")
            write_json(tmp_path / f"turn-{index}.json", {"request": request, "response": response})
            rendered = copy.deepcopy(messages)
            for message in rendered:
                for call in message.get("tool_calls") or []:
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
            ids = prompt_token_ids(
                tokenizer.apply_chat_template(
                    rendered,
                    tools=tools,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            assert response["prompt_token_ids"] == ids
            choice = response["choices"][0]
            assert choice["token_ids"][-1] == tokenizer.eos_token_id
            logprobs = choice["logprobs"]["content"]
            assert len(logprobs) == len(choice["token_ids"])
            assert all(math.isfinite(item["logprob"]) for item in logprobs)
            message = choice["message"]
            assert not message.get("reasoning") and not message.get("reasoning_content")
            if index == 0:
                assert choice["finish_reason"] == "tool_calls"
                calls = message["tool_calls"]
                assert len(calls) == 1 and calls[0]["function"]["name"] == "sum"
                assert json.loads(calls[0]["function"]["arguments"]) == {"a": 17, "b": 25}
                messages = [
                    *messages,
                    {"role": "assistant", "content": message["content"], "tool_calls": calls},
                    {"role": "tool", "tool_call_id": calls[0]["id"], "content": "42"},
                ]
            else:
                assert choice["finish_reason"] == "stop"
                assert message["content"].strip() == "42"
