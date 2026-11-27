"""CoDaPO parity against the independent Apollo v2 implementation."""

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from alphahebe.optimization.methods.model.codapo import CoDaPOConfig

torch = pytest.importorskip("torch")
DataProto = pytest.importorskip("verl").DataProto
get_adv_estimator_fn = pytest.importorskip(
    "verl.trainer.ppo.core_algos", exc_type=ImportError
).get_adv_estimator_fn

from alphahebe.backends.verl.on_policy.codapo import (  # noqa: E402 - requires optional providers above
    CoDaPOLearning,
    compute_codapo_advantage,
    reorganize_batch_for_odd_step,
    select_codapo_top_questions,
)

ORACLE_SHA256 = "cd3914dbe8fa0d62f75803fd53c351f563f63c992f8a2d44ac06d9663bb21ca5"


@pytest.fixture(scope="module")
def v2_oracle():
    name = os.environ.get("HEBE_CODAPO_V2_ORACLE")
    if not name:
        pytest.skip("v2 parity unverified: set HEBE_CODAPO_V2_ORACLE to the pinned core_algos.py")
    path = Path(name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ORACLE_SHA256
    spec = importlib.util.spec_from_file_location("apollo_v2_codapo_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_codapo_advantage


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("offset", [0.0, 0.1, 0.35])
@pytest.mark.parametrize("masked", [False, True])
def test_advantages_returns_and_weights_match_v2(v2_oracle, normalize, offset, masked):
    generator = torch.Generator().manual_seed(42)
    rewards = torch.zeros(16, 64)
    success = torch.randint(0, 2, (16,), generator=generator).float()
    mask = torch.ones_like(rewards)
    if masked:
        mask[::2, 9:] = 0
    last_token = mask.sum(-1).long() - 1
    rewards[torch.arange(16), last_token] = success
    old = -torch.rand(16, 64, generator=generator)
    groups = np.array([f"q{i // 4}" for i in range(16)])
    expected = v2_oracle(
        rewards, mask, old, groups, norm_adv_by_std_in_grpo=normalize, weight_offset=offset
    )
    batch = {"old_log_probs": old}
    estimator = get_adv_estimator_fn("codapo")
    assert estimator is compute_codapo_advantage
    advantages, returns = estimator(
        rewards,
        mask,
        groups,
        batch=batch,
        outcome_scores=success,
        norm_adv_by_std_in_grpo=normalize,
        weight_offset=offset,
    )
    for actual, reference in zip(
        (advantages, returns, batch["codapo_weights"]), expected, strict=True
    ):
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
    weights = expected[2][::4]
    threshold = torch.quantile(weights, 0.75)
    selected = [f"q{i}" for i, value in enumerate(weights) if value >= threshold]
    assert select_codapo_top_questions(batch["codapo_weights"], groups, 0.75) == selected


def test_quantile_ties_exclude_reordered_padding():
    groups = ["a", "__pad_1__", "b", "c", "d", "__pad_2__", "b"]
    weights = torch.tensor([0.1, 5.0, 0.8, 0.8, 0.2, 0.0, 0.8])
    assert select_codapo_top_questions(weights, groups, 0.75) == ["b", "c"]
    with pytest.raises(ValueError, match="at least one real question"):
        select_codapo_top_questions(weights[1:2], groups[1:2], 0.75)
    weights[-1] = 0.7
    with pytest.raises(ValueError, match="differs within"):
        select_codapo_top_questions(weights, groups, 0.75)


@pytest.mark.parametrize("terminal", [None, [True, 0.25, False, False]])
def test_terminal_success_required_and_strict(terminal):
    data = _training_rows([-2.0, 0.6, 1.0, 0.2], terminal)
    with pytest.raises(ValueError, match="explicit boolean terminal success"):
        CoDaPOLearning(CoDaPOConfig()).compute_advantage(data, 0, {}, normalize=True)


def _training_rows(rewards, terminal):
    columns = {
        "uid": np.array(["one", "one", "two", "two"], dtype=object),
        "task_id": np.array(["a", "a", "b", "b"], dtype=object),
        "question_key": np.array(["text-a", "text-a", "text-b", "text-b"], dtype=object),
    }
    if terminal is not None:
        columns["is_success_terminal"] = np.array(terminal, dtype=object)
    return DataProto.from_dict(
        tensors={
            "response_mask": torch.ones(4, 1),
            "token_level_rewards": torch.tensor(rewards).unsqueeze(-1),
            "old_log_probs": torch.full((4, 1), -0.4),
        },
        non_tensors=columns,
    )


def test_shaped_rewards_change_advantages_but_keep_success_weights():
    shaped = _training_rows([-2.0, 0.6, 1.0, 0.2], [True, False, False, False])
    clean = _training_rows([1.0, 0.0, 0.0, 0.0], [True, False, False, False])
    for data in (shaped, clean):
        CoDaPOLearning(CoDaPOConfig()).compute_advantage(data, 0, {}, normalize=True)
    torch.testing.assert_close(shaped.batch["codapo_weights"], clean.batch["codapo_weights"])
    assert shaped.batch["codapo_weights"][0] > shaped.batch["codapo_weights"][2]
    assert shaped.batch["advantages"][0] < 0 < clean.batch["advantages"][0]


@pytest.mark.parametrize("repeat_count,expected", [(1, [0, 2, 3, 0, 2]), (2, [0, 2, 0, 2, 3])])
def test_reorganize_uses_question_identity_and_preserves_duplicate_order(repeat_count, expected):
    tasks = ["a", "b", "c", "d", "e"]
    question_by_task = dict(zip(tasks, ["same", "other", "same", "selected", "other"], strict=True))
    batch = DataProto.from_dict(
        tensors={"position": torch.arange(5), "prompt": torch.ones(5, 2)},
        non_tensors={
            "task_id": np.array(tasks, dtype=object),
            "uid": np.array(tasks, dtype=object),
        },
    )
    focused = reorganize_batch_for_odd_step(
        batch, question_by_task, {"same", "selected"}, repeat_count
    )
    assert focused.batch["position"].tolist() == expected
    assert focused.non_tensor_batch["task_id"].tolist() == [tasks[i] for i in expected]
    assert focused.non_tensor_batch["uid"].tolist() == tasks
    assert batch.batch["position"].tolist() == list(range(5))
    with pytest.raises(ValueError, match="entire selected"):
        reorganize_batch_for_odd_step(batch, question_by_task, {"missing"}, repeat_count)
    with pytest.raises(ValueError, match="missing the selected question identities"):
        reorganize_batch_for_odd_step(batch, {"a": "same"}, {"same"}, repeat_count)


def test_odd_step_without_even_selection_fails():
    with pytest.raises(RuntimeError, match="preceding even step"):
        CoDaPOLearning(CoDaPOConfig()).before_rollout(None, 1, {})


def test_registry_is_lazy_in_a_fresh_interpreter():
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
from verl.trainer.ppo.core_algos import ADV_ESTIMATOR_REGISTRY
import alphahebe.optimization.lifecycle.contracts.training
import alphahebe.backends.verl.on_policy.grpo
assert "alphahebe.backends.verl.on_policy.codapo" not in sys.modules
assert "codapo" not in ADV_ESTIMATOR_REGISTRY
import alphahebe.backends.verl.on_policy.codapo
assert ADV_ESTIMATOR_REGISTRY["codapo"].__module__ == "alphahebe.backends.verl.on_policy.codapo"
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"percentile": 0},
        {"percentile": 1},
        {"percentile": True},
        {"repeat_count": 0},
        {"repeat_count": 1.5},
        {"repeat_count": True},
        {"weight_offset": float("nan")},
        {"weight_offset": -1},
    ],
)
def test_invalid_focused_configuration(options):
    with pytest.raises(ValueError, match="codapo"):
        CoDaPOConfig(**options)
