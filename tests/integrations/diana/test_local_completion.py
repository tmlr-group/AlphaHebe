"""Length limits are not terminal model answers, including checkpoint SFT capture."""

from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")

from alphahebe.integrations.diana.model_harness import LocalModelHarness

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("eos", [0, 1])
def test_local_capture_requires_native_termination(eos):
    class Model:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=eos)

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[[-1000.0, 0.0]]]))

    harness = LocalModelHarness()
    harness.model = Model()
    harness.plan = SimpleNamespace(max_new_tokens=2, temperature=1.0)
    if eos == 1:
        assert harness._sample([0], 1).response_token_ids == (1,)
    else:
        with pytest.raises(ValueError, match="without completing"):
            harness._sample([0], 1)
