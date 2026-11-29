"""One resolved policy, distinct GEPA/stateless and Meta/Pi execution."""

import copy
import json

import pytest

from alphahebe.integrations.diana.optimization.runtime_presets import (
    apply_runtime_preset,
    load_optimizer_config,
)
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.providers.openai import OpenAIMessageLLM


def preset():
    return {
        "schema": "alphahebe.runtime-preset.v1",
        "pi_version": "1.5.0",
        "model": "fixture",
        "context_window": 262144,
        "output_budget": "remaining_context",
        "reasoning": "xhigh",
        "sampling": {"temperature": 0, "top_p": 1, "seed": 7},
        "compaction": {"enabled": True, "reserve_tokens": 32144, "keep_recent_tokens": 20000},
        "transient_retries": 3,
    }


def recipe(method):
    return {
        "method": method,
        "runtime_preset": "shared.json",
        "artifact": {
            "agent": {"name": "pi", "config": {"api_base": None, "timeout": None, "max_turns": 20}}
        },
        "optimizer": {
            "reflection": {
                "base_url": None,
                "response_format": "json_object",
                "max_attempts_per_round": 2,
            },
            "budget": {},
            "proposer": {
                "kind": "pi",
                "runtime": {
                    "provider": "fixture",
                    "api_key_env": "FIXTURE_KEY",
                    "base_url": "http://fixture.invalid/v1",
                },
            },
        },
    }


@pytest.mark.parametrize("method", ["gepa", "meta_harness"])
def test_delivery_recovery_is_explicit_and_shared(method):
    policy = {**preset(), "solver_final_response_retries": 1}
    resolved = apply_runtime_preset(recipe(method), policy)
    assert resolved["artifact"]["agent"]["config"]["final_response_retries"] == 1
    with pytest.raises(ValueError, match="final_response_retries"):
        apply_runtime_preset(recipe(method), {**policy, "solver_final_response_retries": True})
    config = recipe(method)
    config["artifact"]["agent"]["config"]["final_response_retries"] = 1
    with pytest.raises(ValueError, match="conflict"):
        apply_runtime_preset(config, policy)


@pytest.mark.parametrize("method", ["gepa", "meta_harness"])
def test_shared_role_parity_and_no_mutation(method):
    original = recipe(method)
    before = copy.deepcopy(original)
    resolved = apply_runtime_preset(original, preset())
    assert original == before
    solver = resolved["artifact"]["agent"]["config"]
    assert solver["context_window"] == 262144 and solver["reasoning"] == "xhigh"
    assert "max_tokens" not in solver and "thinking_budget" not in solver
    assert solver["runtime_settings"]["sampling"]["seed"] == 7
    assert solver["timeout"] is None and solver["max_turns"] == 20
    assert resolved["runtime_preset"]["settings"] == preset()
    if method == "gepa":
        options = {**resolved["optimizer"]["reflection"], "base_url": "http://fixture.invalid/v1"}
        from types import SimpleNamespace

        model = OpenAIMessageLLM(**options, client=SimpleNamespace())
        assert model.run_identity["output_budget"] == "remaining_context"
        assert model.run_identity["thinking_token_budget"] is None
    else:
        options = resolved["optimizer"]["proposer"]["runtime"]
        runtime = PiOptimizerConfig(**options)
        assert runtime.auto_compaction and runtime.max_tokens is None
        assert runtime.compaction_reserve_tokens == 32144 and runtime.thinking_level == "xhigh"


@pytest.mark.parametrize(
    "key,value", [("model", "fixture"), ("max_tokens", 81920), ("thinking_budget", 8192)]
)
def test_solver_conflicts_are_rejected_even_if_matching(key, value):
    config = recipe("gepa")
    config["artifact"]["agent"]["config"][key] = value
    with pytest.raises(ValueError, match="conflict"):
        apply_runtime_preset(config, preset())


def test_relative_file_resolution(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(recipe("gepa")))
    (tmp_path / "shared.json").write_text(json.dumps(preset()))
    assert load_optimizer_config(path)["runtime_preset"]["digest"]
