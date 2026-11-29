"""Real cached tokenizer/vLLM parser with constructed native outputs, not GPU evidence."""

import asyncio
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")
pytest.importorskip("vllm")

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.serving.token_capture import NativeCapture
from alphahebe.integrations.diana.training.rollout import LiveChatBackend
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


@pytest.fixture
def setup():
    from transformers import AutoTokenizer

    model = os.environ.get("ALPHAHEBE_TEST_MODEL")
    if model is None:
        pytest.skip("set ALPHAHEBE_TEST_MODEL to an existing cached Qwen3 tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    plan = SamplingPlan(
        "r", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 128, 1.0, 1
    )

    class Client:
        output = '<tool_call>\n{"name":"bash","arguments":{"command":"echo 42"}}\n</tool_call>'
        eos = True
        seen = []

        async def generate(self, request_id, *, prompt_ids, sampling_params):
            self.seen.append((prompt_ids, sampling_params))
            ids = tokenizer.encode(self.output, add_special_tokens=False)
            if self.eos:
                ids.append(tokenizer.eos_token_id)
            return SimpleNamespace(
                token_ids=ids, log_probs=[-0.5] * len(ids), stop_reason="completed"
            )

    client = Client()
    parser = os.environ.get("ALPHAHEBE_TEST_TOOL_CALL_PARSER", "hermes")
    if parser == "qwen3_coder":
        client.output = (
            "<tool_call>\n<function=bash>\n<parameter=command>echo 42</parameter>\n"
            "</function>\n</tool_call>"
        )
    backend = LiveChatBackend(
        client,
        tokenizer,
        plan,
        4096,
        "step-1-sync-1",
        tool_call_parser=parser,
        vllm_version=os.environ.get("ALPHAHEBE_TEST_VLLM_VERSION", "0.12.0"),
    )
    capture = NativeCapture(plan, "task", 0, backend.model_name, 4, require_logprobs=True)
    request = {
        "model": backend.model_name,
        "messages": [{"role": "user", "content": "run echo 42"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        ],
    }
    return client, backend, capture, request


def test_real_parser_preserves_native_tool_targets_and_second_call_context(setup):
    client, backend, capture, request = setup
    payload = capture.prepare(request)
    result = backend.complete(payload)
    capture.record(payload, result)
    message = result["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "bash"
    request["messages"] += [
        message,
        {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "42"},
    ]
    client.output = "42"
    payload = capture.prepare(request)
    capture.record(payload, backend.complete(payload))
    turns = capture.finish()
    assert len(turns) == 2 and all(t.behavior_log_probs for t in turns)
    assert len(turns[1].prompt_token_ids) > len(turns[0].prompt_token_ids)
    assert client.seen[0][1]["logprobs"] is True


def test_folded_length_stop_is_rejected(setup):
    client, backend, capture, request = setup
    client.eos = False
    client.output = "plausible final answer"
    with pytest.raises(ValueError, match="EOS"):
        backend.complete(capture.prepare(request))


def test_unparseable_tool_action_does_not_become_final_answer(setup):
    client, backend, capture, request = setup
    client.output = "<tool_call>NOT JSON</tool_call>"
    with pytest.raises(ValueError, match="unparseable"):
        backend.complete(capture.prepare(request))


def test_stalled_native_client_respects_episode_timeout(setup):
    client, backend, capture, request = setup
    cancelled = []

    async def stalled(**kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    client.generate = stalled
    backend.timeout = 0.01
    with pytest.raises(TimeoutError):
        backend.complete(capture.prepare(request))
    assert cancelled == [True]
