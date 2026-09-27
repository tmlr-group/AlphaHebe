"""Single-call tasks terminate at EOS or their explicit output budget."""

from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")

from alphahebe.integrations.diana.model_harness import LocalModelHarness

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
