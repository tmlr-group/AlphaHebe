"""Adapter guard/lifecycle checks; not claims of a GPU or real CLI execution."""

from dataclasses import asdict
from threading import Lock
from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana._internal.native_config import validate_settings
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.models.opencode import OpenCodeHarness
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.diana.training.batch_sampling import DianaTrainingSampler
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


def test_auto_import_does_not_change_existing_harnesses():
    envelope = EvaluationEnvelope({"benchmark_name": "fixture", "scorer_name": "fixture"})
    result = ModelHarnessConfig("hebe_opencode").envelope(envelope)
    assert result.imports == ("alphahebe.integrations.diana.models.opencode",)
    assert ModelHarnessConfig("opencode").envelope(envelope).imports == ()


def test_grpo_rejected_before_any_sampler_execution(tmp_path):
    envelope = EvaluationEnvelope({"benchmark_name": "fixture", "scorer_name": "fixture"})
    plan = SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 4, 1.0, 2
    )
    payload = DianaAgentConfigCodec().dump({"name": "hebe_opencode", "version": "1", "config": {}})
    with pytest.raises(ValueError, match="SFT-only"):
        DianaTrainingSampler(tmp_path / "unused", envelope).sample(payload, plan, algorithm="grpo")
    assert not (tmp_path / "unused").exists()


def test_public_task_boundary_precedes_side_effects():
    harness = OpenCodeHarness()
    with pytest.raises(PermissionError):
        harness.solve(SimpleNamespace(ground_truth="private"))
    with pytest.raises(ValueError, match="text tasks"):
        harness.solve(SimpleNamespace(ground_truth=None, attachments={"file": b"x"}))
    harness.teardown()


def test_malformed_config_does_not_start_services():
    harness = OpenCodeHarness()
    with pytest.raises(ValueError, match="settings"):
        harness.setup({"api_base": "https://arbitrary-provider.example"})


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_model_calls", 0),
        ("max_model_len", True),
        ("timeout", -1),
        ("startup_timeout", 0),
        ("gpu_memory_utilization", float("nan")),
        ("gpu_memory_utilization", 1),
    ],
)
def test_invalid_bounds_rejected(field, value):
    import sys

    settings = {
        "inference_python": sys.executable,
        "max_model_calls": 4,
        "max_model_len": 100,
        "timeout": 10,
        "startup_timeout": 10,
        "gpu_memory_utilization": 0.3,
    }
    settings[field] = value
    with pytest.raises(ValueError):
        validate_settings(settings)


def test_sample_outside_plan_rejected_without_loading_model():
    harness = OpenCodeHarness()
    harness.plan = SamplingPlan(
        "r", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 1, 4, 1.0, 1
    )
    task = SimpleNamespace(
        ground_truth=None, attachments={}, task_id="task", metadata={"sample_index": True}
    )
    with pytest.raises(ValueError, match="authorized plan"):
        harness.solve(task)
    assert asdict(harness.plan)["group_size"] == 1


def test_episode_does_not_rehash_published_weights(monkeypatch):
    from alphahebe.integrations.diana.models import opencode as opencode_training

    harness = OpenCodeHarness()
    harness.plan = SamplingPlan(
        "r", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 1, 4, 1.0, 1
    )

    def forbid_verification():
        pytest.fail("sampling must not rehash published model weights")

    harness.checkpoint = SimpleNamespace(verify=forbid_verification, resolve_directory=lambda: None)
    harness.lock = Lock()
    harness.settings = {}
    harness.backend = object()
    response = object()
    monkeypatch.setattr(opencode_training, "run_episode", lambda *args: response)
    task = SimpleNamespace(
        ground_truth=None, attachments={}, task_id="task", metadata={"sample_index": 0}
    )
    assert harness.solve(task) is response
