"""Actual OpenCode public contract, reached before baseline side effects."""

import pytest

from alphahebe.workflows.baselines.dispatch import prepare_plan, run_plan
from alphahebe.workflows.baselines.unified import compile_config
from tests.integration.diana.harnesses.test_unified_preflight import configuration
from tests.integration.diana.harnesses.test_unified_preflight import (
    no_run_effects as _no_run_effects,
)
from tests.unit.experiments.test_baseline_runner import resolved_none_config

no_run_effects = _no_run_effects


@pytest.mark.parametrize("runtime", ["process", "docker", "podman"])
def test_final_opencode_binding_reaches_public_validator_without_work(runtime, no_run_effects):
    raw = configuration("opencode")
    raw["target"]["runtime"] = runtime
    if runtime == "process":
        raw["target"].pop("image")
    route, config = prepare_plan(compile_config(raw))
    assert route == "native"
    cfg = config["artifact"]["agent"]["config"]
    assert cfg["max_tokens"] == 32
    assert cfg["controller_mode"] == ("host" if runtime == "process" else runtime)
    assert "image" not in cfg and "runtime" not in cfg
    assert ("controller_image" in cfg) == (runtime != "process")


@pytest.mark.parametrize(
    "invalid,match",
    [
        ({"ignored_typo": True}, "Unsupported OpenCode"),
        ({"runtime": "process"}, "OpenCode runtime"),
        ({"image": "sha256:" + "b" * 64}, "frozen inputs"),
        ({"temperature": True}, "sampling range"),
        ({"presence_penalty": 0.2}, "Unsupported OpenCode"),
        ({"api_model": "different"}, "same provider model"),
        ({"agent_md_path": "/tmp/agent.md", "agent_md_content": "conflict"}, "not both"),
    ],
)
def test_invalid_opencode_rejects_before_output_budget_or_model(
    invalid, match, tmp_path, no_run_effects
):
    raw = configuration("opencode")
    raw["target"]["runtime"] = "diana"
    raw["target"].pop("image")
    raw["target"]["config"].update(invalid)
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match=match):
        run_plan(compile_config(raw), output)
    assert not output.exists()


def test_legacy_control_arm_unknown_option_rejects_before_output(tmp_path, no_run_effects):
    raw = resolved_none_config()
    raw["harness"] = {"name": "opencode", "config": {"ignored_typo": True}}
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="Unsupported OpenCode"):
        run_plan(compile_config(raw), output)
    assert not output.exists()


def test_host_image_binding_is_rejected_not_ignored(tmp_path, no_run_effects):
    raw = configuration("opencode")
    raw["target"]["runtime"] = "diana"
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="controller_image.*require"):
        run_plan(compile_config(raw), output)
    assert not output.exists()


def test_service_model_with_slash_reaches_actual_host_setup(no_run_effects, monkeypatch):
    from alphadiana.harness.opencode.agent import OpenCodeAgent

    raw = configuration("opencode")
    raw["target"]["runtime"] = "process"
    raw["target"].pop("image")
    raw["target"]["model"]["name"] = "organization/served-model"
    monkeypatch.setenv("OPENAI_MODEL_NAME", "unrelated-ambient-model")
    _, resolved = prepare_plan(compile_config(raw))
    material = resolved["artifact"]["agent"]["config"]
    assert material["model"] == "custom/organization/served-model"
    assert material["model_name"] == "organization/served-model"
    agent = OpenCodeAgent()
    agent.setup(material)
    assert agent._api_model == "organization/served-model"
    assert agent._model_name == "organization/served-model"
