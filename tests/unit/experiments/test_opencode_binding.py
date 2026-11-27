"""Baseline aliases must reach OpenCode's actual configuration owner."""

import copy

import pytest

from alphahebe.workflows.baselines.dispatch import prepare_plan
from alphahebe.workflows.baselines.unified import compile_config
from tests.unit.experiments.test_baseline_config import ale_model_arm
from tests.unit.experiments.test_baseline_runner import resolved_none_config
from tests.unit.experiments.test_unified_dispatch import native_config


@pytest.fixture
def provider_calls(monkeypatch):
    from alphahebe.integrations.diana.runtime import native

    calls = []
    monkeypatch.setattr(
        native, "validate_target_config", lambda value: calls.append(copy.deepcopy(value))
    )
    return calls


def configuration(selected_runtime="process", **settings):
    raw = native_config("gepa")
    raw["target"] = {
        "harness": "opencode",
        "runtime": selected_runtime,
        "model": {"name": "fixture", "api_base": "http://model.invalid/v1"},
        "config": {"max_tokens": 256, **settings},
    }
    return raw


@pytest.mark.parametrize("runtime", ["process", "diana"])
def test_host_binding_uses_no_container_image(runtime, provider_calls, monkeypatch):
    monkeypatch.delenv("OPENCODE_HARNESS_IMAGE", raising=False)
    _, value = prepare_plan(compile_config(configuration(runtime)))
    cfg = value["artifact"]["agent"]["config"]
    assert cfg.get("controller_mode", "host") == "host"
    assert "runtime" not in cfg and "image" not in cfg and "controller_image" not in cfg
    assert provider_calls[-1]["config"] == cfg


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_container_alias_and_image_reach_consumer(runtime, provider_calls):
    raw = configuration(runtime)
    raw["target"]["image"] = "sha256:" + "a" * 64
    _, value = prepare_plan(compile_config(raw))
    cfg = value["artifact"]["agent"]["config"]
    assert cfg["controller_mode"] == runtime
    assert cfg["controller_image"] == raw["target"]["image"]
    assert "image" not in cfg and "runtime" not in cfg
    assert provider_calls[-1]["config"] == cfg


@pytest.mark.parametrize(
    "settings", [{"controller_mode": "podman"}, {"runtime": "swebench_container"}]
)
def test_conflicting_runtime_authorities_fail(settings, provider_calls):
    with pytest.raises(ValueError, match="conflicts"):
        prepare_plan(compile_config(configuration("process", **settings)))
    assert provider_calls == []


def test_image_authority_cannot_silently_override_controller_image(provider_calls):
    raw = configuration("podman", controller_image="sha256:" + "b" * 64)
    raw["target"]["image"] = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match="multiple authorities"):
        prepare_plan(compile_config(raw))
    assert provider_calls == []


def test_legacy_control_arm_also_preflights_opencode(provider_calls):
    raw = resolved_none_config()
    raw["harness"] = {"name": "opencode", "config": {"controller_mode": "host"}}
    route, _ = prepare_plan(compile_config(raw))
    assert route == "legacy"
    assert len(provider_calls) == 1
    assert provider_calls[0]["name"] == "opencode"
    assert "image" not in provider_calls[0]["config"]


@pytest.mark.parametrize("algorithm", ["sft", "grpo", "codapo"])
def test_checkpoint_training_keeps_its_harness_owner(algorithm, tmp_path, monkeypatch):
    from alphahebe.workflows.baselines import runner

    def unexpected_remote_agent(spec):
        pytest.fail("Checkpoint training must not resolve remote agent endpoints")

    monkeypatch.setattr(runner, "_agent_material", unexpected_remote_agent)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    raw = ale_model_arm(algorithm, checkpoint)
    if algorithm == "codapo":
        raw["training"]["codapo"] = {"percentile": 0.5, "repeat_count": 2}
    raw["harness"] = {"name": "opencode"}
    route, spec = prepare_plan(compile_config(raw))
    assert route == "legacy"
    assert spec.training.harness == "hebe_local_model"
    assert spec.model.checkpoint_path == str(checkpoint)
