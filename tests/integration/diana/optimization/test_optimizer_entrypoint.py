"""Endpoint templates and JSON reflection reach the canonical optimizer entrypoint."""

import copy
import json

import pytest

from alphahebe.integrations.diana.optimization import optimize


def configuration():
    def envelope(mode):
        return {
            "configuration": {
                "benchmark_name": "ale_bench",
                "scorer_name": "ale_bench",
                "benchmark_config": {"problem_ids": ["ahc008"], "lite_version": True},
                "scorer_config": {"evaluation_mode": mode},
            },
            "timeout_seconds": None,
        }

    return {
        "method": "gepa",
        "max_trials": 36,
        "artifact": {
            "kind": "configuration",
            "agent": {
                "name": "pi",
                "config": {
                    "api_base": None,
                    "model": "qwen3.8-27b-fp8",
                },
            },
        },
        "search": envelope("public"),
        "promotion": envelope("private"),
        "optimizer": {
            "steps": 10,
            "budget": {"wall_time_s": None},
            "engine": {"reflection_strategy": "json_prompt"},
            "reflection": {
                "base_url": None,
                "model": "qwen3.8-27b-fp8",
                "max_tokens": 4096,
                "request_timeout_s": 900,
                "response_format": "json_object",
                "enable_thinking": False,
                "max_attempts_per_round": 2,
                "retry_max_tokens": 8192,
            },
        },
    }


def bound_configuration():
    return optimize.bind_model_endpoints(
        configuration(),
        solver_api_base="http://solver.invalid/v1",
        reflection_base_url="http://reflection.invalid/v1",
    )


def test_run_cannot_ignore_an_unresolved_preset(tmp_path):
    config = bound_configuration()
    config["runtime_preset"] = "shared.json"
    with pytest.raises(ValueError, match="Resolve runtime_preset"):
        optimize.run(config, tmp_path / "not-created")
    assert not (tmp_path / "not-created").exists()


def test_public_search_accepts_the_bound_ale_problem(tmp_path, monkeypatch):
    config = bound_configuration()
    config["method"] = "meta_harness"
    config["acceptance"] = {"promotion": "disabled"}
    config["optimizer"] = {
        "proposer": {"kind": "pi", "runtime": {"base_url": "http://proposer.invalid/v1"}}
    }
    del config["promotion"]
    config["search"]["configuration"]["benchmark_config"].update(
        problem_ids=["ahc026"], code_language="cpp20", judge_version="202301"
    )

    class BudgetReached(Exception):
        pass

    def stop_before_evaluation(_max_trials):
        raise BudgetReached

    monkeypatch.setattr(optimize, "TrialBudget", stop_before_evaluation)
    output = tmp_path / "not-created"
    with pytest.raises(BudgetReached):
        optimize.run(config, output)
    assert not output.exists()


def test_unbound_endpoints_fail_before_output_or_model_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(optimize, "_run_locked", lambda *_: pytest.fail("execution reached"))
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="api_base is blank"):
        optimize.run(configuration(), output)
    assert not output.exists()
    config = optimize.bind_model_endpoints(
        configuration(), solver_api_base="http://solver.invalid/v1"
    )
    with pytest.raises(ValueError, match="base_url is blank"):
        optimize.run(config, output)
    assert not output.exists()


def test_binding_is_explicit_nonmutating_and_preserves_all_settings():
    original = configuration()
    snapshot = copy.deepcopy(original)
    bound = optimize.bind_model_endpoints(
        original,
        solver_api_base="http://solver.invalid/v1",
        reflection_base_url="http://reflection.invalid/v1",
    )
    assert original == snapshot
    expected = copy.deepcopy(original)
    expected["artifact"]["agent"]["config"]["api_base"] = "http://solver.invalid/v1"
    expected["optimizer"]["reflection"]["base_url"] = "http://reflection.invalid/v1"
    assert bound == expected
    optimize._validate_model_bindings(bound, reflection=None)


@pytest.mark.parametrize("flag", ["solver_api_base", "reflection_base_url"])
def test_cli_cannot_override_a_frozen_endpoint(flag):
    with pytest.raises(ValueError, match="conflicts"):
        optimize.bind_model_endpoints(bound_configuration(), **{flag: "http://other.invalid/v1"})


@pytest.mark.parametrize(
    "endpoint", ["", "file:///tmp/model", "http://name:secret@host/v1", "http://host:bad/v1"]
)
def test_bad_endpoint_is_rejected_without_connection(endpoint):
    with pytest.raises(ValueError):
        optimize.bind_model_endpoints(configuration(), solver_api_base=endpoint)


@pytest.mark.parametrize("change", ["strategy", "json"])
def test_json_strategy_and_transport_cannot_silently_disagree(change, tmp_path):
    config = bound_configuration()
    if change == "strategy":
        config["optimizer"]["engine"]["reflection_strategy"] = "standard"
    else:
        config["optimizer"]["reflection"].pop("response_format")
    with pytest.raises(ValueError, match="json"):
        optimize.run(config, tmp_path / "not-created")
    assert not (tmp_path / "not-created").exists()


def test_run_file_passes_bound_config_to_canonical_run(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(configuration()))
    calls = []

    def fake_run(config, output, *, resume):
        calls.append((config, output, resume))
        return {"status": "fixture-only"}

    monkeypatch.setattr(optimize, "run", fake_run)
    result = optimize.run_file(
        path,
        tmp_path / "out",
        solver_api_base="http://solver.invalid/v1",
        reflection_base_url="http://reflection.invalid/v1",
    )
    assert calls[0][0] == bound_configuration()
    assert calls[0][2] is False
    assert json.loads(path.read_text()) == configuration()
    assert not (tmp_path / "out").exists()
    assert result["status"] == "fixture-only"


@pytest.mark.parametrize("thinking", [False, True])
def test_canonical_run_constructs_transport_from_declared_json_settings(
    tmp_path, monkeypatch, thinking
):
    calls = []

    class ConstructionReached(Exception):
        pass

    def construct(**settings):
        calls.append(settings)
        raise ConstructionReached

    monkeypatch.setattr("alphahebe.integrations.providers.openai.OpenAIMessageLLM", construct)
    monkeypatch.setattr(optimize, "ConfigurationArtifactAdapter", lambda *args, **kwargs: object())
    monkeypatch.setattr(optimize, "DianaExecutor", lambda *args, **kwargs: object())
    config = bound_configuration()
    if thinking:
        config["optimizer"]["reflection"].update(
            enable_thinking=True,
            reasoning_effort="medium",
            thinking_token_budget=8192,
            max_tokens=16384,
            retry_max_tokens=32768,
            request_timeout_s=None,
        )
    with pytest.raises(ConstructionReached):
        optimize.run(config, tmp_path / "fixture-output")
    assert calls == [config["optimizer"]["reflection"]]
    assert not (tmp_path / "fixture-output" / "summary.json").exists()
