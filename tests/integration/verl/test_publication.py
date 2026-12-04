"""A live publication advances only after successful native synchronization."""

from dataclasses import FrozenInstanceError, asdict
from types import SimpleNamespace

import pytest

from alphahebe.backends.verl.rollouts.publication import (
    RolloutPublication,
    synchronize_rollout_weights,
    tokenizer_fingerprints,
)


def test_sync_publishes_after_success_and_preserves_the_previous_snapshot():
    initial = RolloutPublication("model", "tokenizer", actor="policy")
    observed = []

    def synchronize(step):
        observed.append((step, initial.weights_version))

    current, count = synchronize_rollout_weights(
        checkpoint_manager=SimpleNamespace(update_weights=synchronize),
        publication=initial,
        global_step=4,
        previous_sync_count=2,
    )
    assert observed == [(4, "")]
    assert count == 3
    assert initial.weights_version == ""
    assert current.weights_version == "step-4-sync-3"
    assert asdict(current) == {**asdict(initial), "weights_version": "step-4-sync-3"}
    with pytest.raises(FrozenInstanceError):
        current.weights_version = "invented"


def test_failed_sync_does_not_publish_a_policy_that_is_not_served():
    initial = RolloutPublication("model", "tokenizer", weights_version="step-4-sync-3")

    def fail(step):
        raise RuntimeError("replica did not synchronize")

    with pytest.raises(RuntimeError, match="did not synchronize"):
        synchronize_rollout_weights(
            checkpoint_manager=SimpleNamespace(update_weights=fail),
            publication=initial,
            global_step=5,
            previous_sync_count=3,
        )
    assert initial.weights_version == "step-4-sync-3"


def test_invalid_publication_fails_before_engine_side_effects():
    manager = SimpleNamespace(update_weights=lambda step: pytest.fail("must not synchronize"))
    with pytest.raises(TypeError, match="RolloutPublication"):
        synchronize_rollout_weights(
            checkpoint_manager=manager,
            publication={"weights_version": "invented"},
            global_step=1,
            previous_sync_count=0,
        )


@pytest.mark.parametrize("name", ["global_step", "previous_sync_count"])
@pytest.mark.parametrize("value", [True, -1, 1.5])
def test_invalid_publication_counters_fail_before_engine_side_effects(name, value):
    manager = SimpleNamespace(update_weights=lambda step: pytest.fail("must not synchronize"))
    values = {"global_step": 1, "previous_sync_count": 0, name: value}
    with pytest.raises(ValueError, match=name):
        synchronize_rollout_weights(
            checkpoint_manager=manager,
            publication=RolloutPublication("model", "tokenizer"),
            **values,
        )


def test_each_sync_has_a_distinct_version_even_without_an_intervening_update():
    manager = SimpleNamespace(update_weights=lambda step: None)
    first, count = synchronize_rollout_weights(
        checkpoint_manager=manager,
        publication=RolloutPublication("model", "tokenizer"),
        global_step=2,
        previous_sync_count=0,
    )
    second, count = synchronize_rollout_weights(
        checkpoint_manager=manager,
        publication=first,
        global_step=2,
        previous_sync_count=count,
    )
    assert count == 2
    assert first.weights_version == "step-2-sync-1"
    assert second.weights_version == "step-2-sync-2"


def test_tokenizer_revision_and_template_are_stamped_independently():
    options = {
        "_commit_hash": "revision-a",
        "init_kwargs": {},
        "vocab_size": 100,
        "added_tokens_encoder": {"<extra>": 100},
        "chat_template": "template-a",
    }
    original = tokenizer_fingerprints(SimpleNamespace(**options), "tokenizer")
    revised = tokenizer_fingerprints(
        SimpleNamespace(**{**options, "_commit_hash": "revision-b"}), "tokenizer"
    )
    retemplated = tokenizer_fingerprints(
        SimpleNamespace(**{**options, "chat_template": "template-b"}), "tokenizer"
    )
    assert original[0] != revised[0]
    assert original[1] == revised[1]
    assert original[0] == retemplated[0]
    assert original[1] != retemplated[1]


def test_missing_live_template_is_rejected_instead_of_stamped_as_unknown():
    with pytest.raises(ValueError, match="chat template"):
        tokenizer_fingerprints(SimpleNamespace(), "tokenizer")
