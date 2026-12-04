"""Native-token transport regressions using deterministic clients and parser doubles."""

from collections import UserDict
from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.training import rollout as opencode_rollout
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


@pytest.fixture
def setup(monkeypatch):
    calls = SimpleNamespace(imports=[], parsers=[], generates=[], templates=[])
    native = SimpleNamespace(token_ids=[21, 99], log_probs=[-0.1, -0.2], stop_reason="completed")
    parsed = SimpleNamespace(tools_called=False, tool_calls=[], content="answer")
    plan = SamplingPlan("r", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 8, 1.0, 1)

    class Tokenizer:
        eos_token_id = 99
        tokens = [1, 2, 3]
        output = "answer"

        def apply_chat_template(self, messages, **kwargs):
            calls.templates.append((messages, kwargs))
            return self.tokens

        def decode(self, ids, **kwargs):
            assert tuple(ids) == tuple(native.token_ids)
            return self.output

    class Client:
        async def generate(self, **kwargs):
            calls.generates.append(kwargs)
            return native

    class Parser:
        def __init__(self, tokenizer):
            pass

        def extract_tool_calls(self, text, request):
            return parsed

    class Manager:
        @staticmethod
        def get_tool_parser(name):
            calls.parsers.append(name)
            if name == "missing":
                raise KeyError(name)
            return Parser

    def load_module(name):
        calls.imports.append(name)
        return SimpleNamespace(ChatCompletionRequest=SimpleNamespace, ToolParserManager=Manager)

    monkeypatch.setattr(opencode_rollout, "import_module", load_module)
    monkeypatch.setattr(opencode_rollout, "version", lambda package: "0.19.0")
    tokenizer, client = Tokenizer(), Client()
    return SimpleNamespace(
        calls=calls, native=native, parsed=parsed, plan=plan, tokenizer=tokenizer, client=client
    )


def _backend(setup, **kwargs):
    return opencode_rollout.LiveChatBackend(
        setup.client,
        setup.tokenizer,
        setup.plan,
        100,
        "step-1-sync-1",
        vllm_version="0.19.0",
        **kwargs,
    )


def _request(backend):
    return {
        "model": backend.model_name,
        "messages": [{"role": "user", "content": "public task"}],
        "seed": 123,
    }


@pytest.mark.parametrize("modern", [False, True])
def test_exact_version_selects_matching_protocol_and_registered_parser(setup, monkeypatch, modern):
    profile = "0.19.0" if modern else "0.12.0"
    monkeypatch.setattr(opencode_rollout, "version", lambda package: profile)
    kwargs = {"vllm_version": profile, "tool_call_parser": "qwen3_coder"} if modern else {}
    backend = opencode_rollout.LiveChatBackend(
        setup.client, setup.tokenizer, setup.plan, 100, "step-1-sync-1", **kwargs
    )
    result = backend.complete(_request(backend))
    expected_imports = (
        ["vllm.entrypoints.openai.chat_completion.protocol", "vllm.tool_parsers"]
        if modern
        else ["vllm.entrypoints.openai.protocol", "vllm.entrypoints.openai.tool_parsers"]
    )
    assert setup.calls.imports == expected_imports
    assert setup.calls.parsers == (["qwen3_coder"] if modern else ["hermes"])
    assert result["prompt_token_ids"] == [1, 2, 3]
    assert result["choices"][0]["token_ids"] == [21, 99]
    assert result["choices"][0]["native_log_probs"] == [-0.1, -0.2]
    assert setup.calls.generates[0]["sampling_params"]["seed"] == 123
    assert setup.calls.generates[0]["request_id"].startswith("step-1-sync-1:")


def test_actual_runtime_version_must_match_before_import_or_sampling(setup, monkeypatch):
    monkeypatch.setattr(opencode_rollout, "version", lambda package: "0.24.0")
    with pytest.raises(ValueError, match="requested vLLM 0.19.0, found 0.24.0"):
        _backend(setup)
    assert not setup.calls.imports
    assert not setup.calls.generates


def test_unknown_registered_parser_fails_before_sampling(setup):
    with pytest.raises(ValueError, match="unknown.*missing"):
        _backend(setup, tool_call_parser="missing")
    assert not setup.calls.generates


@pytest.mark.parametrize(
    "tokens",
    [[1, 2, 3], (1, 2, 3), [[1, 2, 3]], {"input_ids": [1, 2, 3]}, UserDict(input_ids=[[1, 2, 3]])],
)
def test_chat_template_wrappers_preserve_exact_token_ids(setup, tokens):
    setup.tokenizer.tokens = tokens
    backend = _backend(setup)
    result = backend.complete(_request(backend))
    assert result["prompt_token_ids"] == [1, 2, 3]
    assert setup.calls.generates[0]["prompt_ids"] == [1, 2, 3]


def test_real_tensor_and_transformers_batch_encoding_are_unwrapped_without_retokenizing(setup):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    setup.tokenizer.tokens = transformers.BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})
    backend = _backend(setup)
    assert backend.complete(_request(backend))["prompt_token_ids"] == [1, 2, 3]


@pytest.mark.parametrize(
    "tokens", [[], [[1], [2]], {"attention_mask": [1]}, [True], [1.0], [-1], "rendered text", None]
)
def test_non_native_or_multiple_sequences_rejected_before_sampling(setup, tokens):
    setup.tokenizer.tokens = tokens
    backend = _backend(setup)
    with pytest.raises(ValueError, match="one nonempty native token-ID"):
        backend.complete(_request(backend))
    assert not setup.calls.generates


@pytest.mark.parametrize("failure", ["eos", "logprobs", "completion"])
def test_native_likelihood_and_termination_guards_remain_strict(setup, failure):
    backend = _backend(setup)
    if failure == "eos":
        setup.native.token_ids = [21, 22]
    elif failure == "logprobs":
        setup.native.log_probs = None
    else:
        setup.native.stop_reason = "cancelled"
    with pytest.raises(ValueError, match="EOS|likelihood"):
        backend.complete(_request(backend))


def test_qwen_parser_cannot_silently_drop_a_native_tool_action(setup):
    setup.tokenizer.output = (
        "<tool_call><function=one></function><function=two></function></tool_call>"
    )
    setup.parsed.tools_called = True
    setup.parsed.tool_calls = [SimpleNamespace(model_dump=lambda: {})]
    backend = _backend(setup, tool_call_parser="qwen3_coder")
    with pytest.raises(ValueError, match="partially parsed"):
        backend.complete(_request(backend))


def test_foreign_model_is_rejected_before_tokenization(setup):
    backend = _backend(setup)
    with pytest.raises(ValueError, match="bound model"):
        backend.complete({**_request(backend), "model": "foreign"})
    assert not setup.calls.templates
