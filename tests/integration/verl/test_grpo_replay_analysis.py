"""Check signed PPO clipping, including negative advantages and masked tokens."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("numpy")

import numpy as np

_path = Path(__file__).resolve().parents[3] / "examples/model_opt_methods/analyze_grpo_replay.py"
_spec = importlib.util.spec_from_file_location("hebe_grpo_replay_example", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
compare = _module.compare


def test_clipping_depends_on_advantage_sign_and_applies_dual_clip():
    # All five ratios are outside the interval; only two hit the PPO max.
    ratios = np.array([1.5, 1.5, 0.5, 0.5, 4.0])
    advantages = np.array([1.0, -1.0, 1.0, -1.0, -1.0])
    result = compare(
        np.log(ratios),
        np.zeros(5),
        advantages,
        np.ones(5),
        clip_low=0.2,
        clip_high=0.2,
        dual_clip=3.0,
    )
    assert result["ratio"]["outside_clip_interval"] == 5
    assert result["surrogate"]["clip_active_tokens"] == 2
    assert result["surrogate"]["dual_clip_active_tokens"] == 1
    # Losses are [-1.2, 1.5, -0.5, 0.8, 3.0].
    assert result["surrogate"]["loss"] == pytest.approx(0.72)
    assert result["surrogate"]["unit_ratio_loss"] == pytest.approx(0.2)


def test_mask_excludes_nonfinite_padding_and_perfect_match_has_no_bias():
    values = np.array([[-0.2, -1.5, np.nan]])
    result = compare(
        values,
        values.copy(),
        np.array([[2.0, -1.0, np.nan]]),
        np.array([[1, 1, 0]]),
        clip_low=0.1,
        clip_high=0.3,
        dual_clip=3.0,
    )
    assert result["tokens"] == 2
    assert result["abs_logprob"]["max"] == 0
    assert result["surrogate"]["loss"] == -0.5
    assert result["surrogate"]["loss_change_from_unit_ratio"] == 0


@pytest.mark.parametrize("mask", [np.array([0, 0]), np.array([1, 2])])
def test_analysis_rejects_empty_or_nonbinary_mask(mask):
    with pytest.raises(ValueError, match="mask"):
        compare(
            np.zeros(2), np.zeros(2), np.ones(2), mask, clip_low=0.2, clip_high=0.2, dual_clip=3.0
        )


def test_analysis_rejects_nonfinite_scored_tokens():
    with pytest.raises(ValueError, match="nonfinite"):
        compare(
            np.array([np.nan]),
            np.zeros(1),
            np.ones(1),
            np.ones(1),
            clip_low=0.2,
            clip_high=0.2,
            dual_clip=3.0,
        )
