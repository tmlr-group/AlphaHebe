"""Single-turn collector completion guard with a constructed native client."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.training import sampling as diana_sampling
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


@pytest.mark.parametrize("tokens", [[], [3], [3, 9], [3] * 8])
@pytest.mark.parametrize("mapping_default", [False, True])
def test_single_turn_requires_eos_or_explicit_terminal_budget(tokens, mapping_default, monkeypatch):
    plan = SamplingPlan("r", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("t",), 2, 8, 1.0, 0)

    class Client:
        async def generate(self, **kwargs):
            assert kwargs["prompt_ids"] == [1, 2]
            return SimpleNamespace(
                token_ids=tokens, log_probs=[-0.5] * len(tokens), stop_reason="completed"
            )

    def template(*args, **kwargs):
        if mapping_default and kwargs.get("return_dict", True):
            return {"input_ids": [1, 2], "attention_mask": [1, 1]}
        return [1, 2]

    tokenizer = SimpleNamespace(
        eos_token_id=9,
        apply_chat_template=template,
        decode=lambda *a, **k: "answer",
    )
    registered = {}
    monkeypatch.setattr(
        diana_sampling.AgentRegistry, "register", lambda name, cls: registered.update({name: cls})
    )

    def execute(request):
        harness = registered["hebe_training_client"]()
        harness.setup({"sampling_plan": asdict(plan)})
        return harness.solve(
            SimpleNamespace(
                ground_truth=None,
                attachments={},
                metadata={"sample_index": 0},
                task_id="t",
                problem="Q",
            )
        )

    monkeypatch.setattr(diana_sampling, "run_request", execute)
    if tokens and (tokens[-1] == 9 or len(tokens) == 8):
        response = diana_sampling.sample_with_diana(
            Client(), tokenizer, plan, 32, "step-1-sync-1", {"imports": []}
        )
        assert response.metadata["hebe_training"]["trajectory_complete"] is True
        assert response.metadata["hebe_training"]["termination_reason"] == (
            "eos" if tokens[-1] == 9 else "token_budget"
        )
    else:
        with pytest.raises(ValueError, match="complete native"):
            diana_sampling.sample_with_diana(
                Client(), tokenizer, plan, 32, "step-1-sync-1", {"imports": []}
            )


def test_real_tokenizer_batch_encoding_reaches_native_client_as_exact_ids(monkeypatch):
    pytest.importorskip("tokenizers", reason="requires the bounded-chat test profile")
    pytest.importorskip("transformers", reason="requires the bounded-chat test profile")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "Q": 1, "<eos>": 2}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<eos>",
        chat_template="{{ messages[0]['content'] }}",
    )
    messages = [{"role": "user", "content": "Q"}]
    # Transformers5 returns BatchEncoding by default; dictionary keys are not
    # native token IDs. Explicit list output independently defines the oracle.
    expected = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    seen = []

    class Client:
        async def generate(self, **kwargs):
            seen.append(kwargs["prompt_ids"])
            return SimpleNamespace(token_ids=[2], log_probs=[-0.5], stop_reason="completed")

    plan = SamplingPlan("r", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("t",), 2, 8, 1.0, 0)
    registered = {}
    monkeypatch.setattr(
        diana_sampling.AgentRegistry, "register", lambda name, cls: registered.update({name: cls})
    )

    def execute(request):
        harness = registered["hebe_training_client"]()
        harness.setup({"sampling_plan": asdict(plan)})
        return harness.solve(
            SimpleNamespace(
                ground_truth=None,
                attachments={},
                metadata={"sample_index": 0},
                task_id="t",
                problem="Q",
            )
        )

    monkeypatch.setattr(diana_sampling, "run_request", execute)
    response = diana_sampling.sample_with_diana(
        Client(), tokenizer, plan, 32, "step-1-sync-1", {"imports": []}
    )
    assert seen == [expected]
    assert response.metadata["hebe_training"]["turns"][0]["prompt_token_ids"] == tuple(expected)
    assert response.token_usage == {"prompt_tokens": len(expected), "completion_tokens": 1}
