"""Single-call tasks terminate at EOS or their explicit output budget."""

import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.models.harness import LocalModelHarness
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TokenTurn

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("eos", [0, 1])
def test_local_capture_terminates_at_eos_or_budget(eos):
    class Model:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=eos)

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[[-1000.0, 0.0]]]), past_key_values=None)

    harness = LocalModelHarness()
    harness.model = Model()
    harness.plan = SimpleNamespace(max_new_tokens=2, temperature=1.0)
    if eos == 1:
        assert harness._sample([0], 1).response_token_ids == (1,)
    else:
        assert harness._sample([0], 1).response_token_ids == (1, 1)


@pytest.mark.parametrize("prompt", [{"input_ids": [[1, 2]]}, {"input_ids": [[1], [2]]}])
def test_local_capture_normalizes_only_one_batched_chat_prompt(prompt):
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return prompt

        def decode(self, *args, **kwargs):
            return "answer"

    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    harness = LocalModelHarness()
    harness.plan = SamplingPlan("round", policy, ("task",), 1, 4, 1.0, 0)
    harness.checkpoint = SimpleNamespace(policy=policy)
    harness.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=0))
    harness.tokenizer = Tokenizer()
    harness.system_prompt = ""
    harness.lock = threading.Lock()
    harness._sample = lambda ids, seed: TokenTurn(tuple(ids), (0,), (1,), (0.0,))
    task = SimpleNamespace(
        task_id="task",
        problem="Q",
        metadata={"sample_index": 0},
        ground_truth=None,
        attachments=(),
    )

    if len(prompt["input_ids"]) == 1:
        response = harness.solve(task)
        assert response.token_usage["prompt_tokens"] == 2
        assert response.metadata["hebe_training"]["turns"][0]["prompt_token_ids"] == (1, 2)
    else:
        with pytest.raises(ValueError, match="exactly one prompt"):
            harness.solve(task)
