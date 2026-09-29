"""Configuration/capability tests; no claim of external harness training support."""

from dataclasses import asdict

import pytest

from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.model_config import (
    ModelHarnessConfig,
    validate_checkpoint_harness,
)


def test_config_is_frozen_and_roundtrips():
    settings = {"system_prompt": "Use feedback", "max_turns": 3}
    config = ModelHarnessConfig("multi_turn_plugin", config=settings, imports=("custom_harness",))
    digest = config.digest
    settings["max_turns"] = 9
    assert config.config["max_turns"] == 3
    assert ModelHarnessConfig(**asdict(config)).digest == digest


@pytest.mark.parametrize(
    "field",
    [
        "checkpoint",
        "device",
        "hebe_sampling",
        "hebe_checkpoint_contract",
        "_execution_id",
        "api_key",
    ],
)
def test_reserved_binding_and_credentials_cannot_be_overridden(field):
    with pytest.raises(ValueError):
        ModelHarnessConfig("agent", config={field: "override"})


def test_imports_merge_without_selecting_a_fallback():
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [{"id": "task", "problem": "public", "answer": "private"}]
            },
        },
        imports=("scorer_plugin",),
    )
    config = ModelHarnessConfig("external", imports=("agent_plugin",))
    assert config.envelope(envelope).imports == ("agent_plugin", "scorer_plugin")
    assert "alphahebe.integrations.diana.model_harness" not in config.envelope(envelope).imports


@pytest.mark.parametrize(
    "name,module",
    [
        ("hebe_local_model", "model_harness"),
        ("hebe_opencode", "opencode_training"),
        ("hebe_pi", "pi_training"),
        ("hebe_deepseek", "deepseek_training"),
    ],
)
def test_checkpoint_adapters_import_only_their_own_implementation(name, module):
    envelope = EvaluationEnvelope({"benchmark_name": "fixture", "scorer_name": "fixture"})
    assert ModelHarnessConfig(name).envelope(envelope).imports == (
        f"alphahebe.integrations.diana.{module}",
    )
    assert ModelHarnessConfig("pi").envelope(envelope).imports == ()


def test_non_training_harness_rejected_before_setup():
    class OrdinaryHarness:
        def setup(self, config):
            pytest.fail("must not load a model or launch a tool")

    material = {"name": "ordinary", "config": {"hebe_checkpoint_contract": "v1"}}
    with pytest.raises(ValueError, match="lacks checkpoint-v1"):
        validate_checkpoint_harness(OrdinaryHarness, material)


def test_checkpoint_contract_is_an_explicit_plugin_capability():
    class CompatibleHarness:
        hebe_checkpoint_contract = "v1"

    validate_checkpoint_harness(
        CompatibleHarness, {"name": "plugin", "config": {"hebe_checkpoint_contract": "v1"}}
    )
