"""Invalid requests fail before importing distributed training dependencies."""

from dataclasses import asdict

import pytest

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.apollo.grpo import run_request
from alphahebe.search.model.sampling import SamplingPlan


def request():
    plan = SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 4, 1.0, 0
    )
    return {
        "checkpoint": {},
        "sampling_plan": asdict(plan),
        "training_envelope": {"configuration": {}},
        "output_dir": "/unwritten",
        "total_steps": 2,
        "learning_rate": 0.001,
        "micro_batch_size": 2,
        "max_prompt_tokens": 64,
    }


@pytest.mark.parametrize("field", ["total_steps", "micro_batch_size", "max_prompt_tokens"])
@pytest.mark.parametrize("value", [True, 0, -1, 1.5])
def test_invalid_integer_settings_fail_before_runtime(field, value):
    with pytest.raises(ValueError, match=field):
        run_request({**request(), field: value})


@pytest.mark.parametrize("value", [True, 0, -1, float("inf"), float("nan")])
def test_invalid_learning_rate_fails_before_runtime(value):
    with pytest.raises(ValueError, match="learning_rate"):
        run_request({**request(), "learning_rate": value})


def test_unknown_training_settings_are_not_ignored():
    with pytest.raises(ValueError, match="fields"):
        run_request({**request(), "allow_stale": True})


def test_singleton_group_rejected():
    data = request()
    data["sampling_plan"]["group_size"] = 1
    with pytest.raises(ValueError, match="at least two"):
        run_request(data)


@pytest.mark.parametrize(
    "harness", [{}, {"name": "arbitrary"}, {"name": "hebe_opencode", "version": "2"}]
)
def test_invalid_live_harness_is_not_ignored(harness):
    with pytest.raises((TypeError, ValueError)):
        run_request({**request(), "harness": harness})


def test_implicit_padding_is_not_used_to_complete_groups():
    with pytest.raises(ValueError, match="microbatch"):
        run_request({**request(), "micro_batch_size": 3})
