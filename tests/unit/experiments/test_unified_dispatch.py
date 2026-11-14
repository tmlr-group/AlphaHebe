"""Observe the native consumer configuration, not just YAML acceptance."""

from __future__ import annotations

import copy
from dataclasses import asdict

import pytest

from alphahebe.experiments.dispatch import _budget, prepare_plan, run_plan
from alphahebe.experiments.unified import (
    BudgetLedger,
    BudgetSpec,
    UnifiedSpecificationError,
    compile_config,
)


def native_config(method="textgrad"):
    envelopes = {}
    for authority, problem in (("search", "public task"), ("promotion", "private task")):
        envelopes[authority] = {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "math",
                "num_samples": 1,
                "benchmark_config": {
                    "problems": [{"id": authority, "problem": problem, "answer": "7"}]
                },
            }
        }
    return {
        "schema": "alphahebe.baseline-unified.v1",
        "method": method,
        "mode": "optimization",
        "target": {
            "harness": "pi",
            "runtime": "process",
            "model": {"name": "solver", "api_base": "http://127.0.0.1:18952/v1"},
            "config": {"max_tokens": 123, "pi_executable": "/tmp/pi"},
        },
        "artifact": {"kind": "prompt", "prompt": "Solve carefully."},
        "optimizer": {},
        "internal_models": {
            "reflection": {
                "model": "reflector",
                "base_url": "http://127.0.0.1:18952/v1",
                "max_tokens": 456,
            }
        },
        "measurement": envelopes,
        "search": {"iterations": 2, "max_trials": 8},
        "budgets": {
            "solver_calls": 3,
            "target_measurements": 4,
            "reflection_calls": 5,
            "wall_seconds": 60,
            "output_tokens": 789,
        },
    }


def test_native_target_and_reflection_reach_separate_consumers():
    route, config = prepare_plan(compile_config(native_config()))
    assert route == "native"
    assert config["artifact"] == {
        "kind": "configuration",
        "agent": {
            "name": "pi",
            "version": "model-deployment-v1",
            "config": {
                "model": "solver",
                "api_base": "http://127.0.0.1:18952/v1",
                "runtime": "process",
                "max_tokens": 123,
                "pi_executable": "/tmp/pi",
                "system_prompt": "Solve carefully.",
            },
        },
    }
    assert config["optimizer"]["reflection"]["model"] == "reflector"
    assert config["optimizer"]["reflection"]["max_tokens"] == 456
    assert config["optimizer"]["budget"] == {
        "task_calls": 3,
        "verify_calls": 4,
        "reflection_calls": 5,
        "wall_time_s": 60,
        "max_tokens": 789,
        "seed": 0,
    }
    assert config["optimizer"]["steps"] == 2
    assert (
        config["search"]["configuration"]["benchmark_config"]["problems"][0]["problem"]
        == "public task"
    )
    assert (
        config["promotion"]["configuration"]["benchmark_config"]["problems"][0]["problem"]
        == "private task"
    )


def test_native_benchmark_sample_count_is_used_without_unified_override():
    raw = native_config("gepa")
    raw["measurement"] = {
        "benchmark": {"name": "ale_bench", "config": {"problem_ids": ["ahc027"]}, "num_samples": 3}
    }
    _, config = prepare_plan(compile_config(raw))
    assert config["search"]["configuration"]["num_samples"] == 3
    assert config["promotion"]["configuration"]["num_samples"] == 3


def test_native_benchmark_and_direct_envelopes_cannot_both_own_measurement():
    raw = native_config("gepa")
    raw["measurement"]["benchmark"] = {
        "name": "ale_bench",
        "config": {"problem_ids": ["ahc027"]},
    }
    with pytest.raises(ValueError, match="benchmark.*envelopes"):
        prepare_plan(compile_config(raw))


def test_native_per_envelope_samples_override_omitted_benchmark_count():
    raw = native_config("gepa")
    raw["measurement"] = {
        "benchmark": {"name": "ale_bench", "config": {"problem_ids": ["ahc027"]}},
        "search_samples": 2,
        "promotion_samples": 3,
    }
    _, config = prepare_plan(compile_config(raw))
    assert config["search"]["configuration"]["num_samples"] == 2
    assert config["promotion"]["configuration"]["num_samples"] == 3
    raw["measurement"]["benchmark"]["num_samples"] = 2
    with pytest.raises(ValueError, match="promotion_samples conflicts"):
        prepare_plan(compile_config(raw))


def test_native_direct_envelopes_supply_sampling_without_unified_override():
    raw = native_config("gepa")
    raw["measurement"]["search"]["configuration"]["num_samples"] = 2
    raw["measurement"]["promotion"]["configuration"]["num_samples"] = 3
    _, config = prepare_plan(compile_config(raw))
    assert config["search"]["configuration"]["num_samples"] == 2
    assert config["promotion"]["configuration"]["num_samples"] == 3
    raw["measurement"]["search_samples"] = 4
    with pytest.raises(ValueError, match="search_samples conflicts"):
        prepare_plan(compile_config(raw))


def test_dispatch_constructs_native_bridge_without_callbacks(tmp_path, monkeypatch):
    import alphahebe.integrations.diana.optimize as native

    observed = []
    monkeypatch.setattr(
        native, "run", lambda config, output, **kw: observed.append(config) or {"promoted": False}
    )
    report = run_plan(compile_config(native_config()), tmp_path)
    assert report["method"] == "textgrad"
    assert observed[0]["artifact"]["agent"]["config"]["system_prompt"] == "Solve carefully."


@pytest.mark.parametrize(
    "change",
    [
        {"measurement": {"repeats": 2}},
        {"budgets": {"improver_calls": 1}},
        {"artifact": {"constraints": {"x": 2}}},
        {"search": {"frontier": "ignore"}},
        {"internal_models": {"critic": {"model": "ignored"}}},
        {"optimizer": {"unknown": True}},
    ],
)
def test_unsupported_settings_fail_before_work(change, tmp_path):
    raw = native_config()
    for name, values in change.items():
        raw[name].update(values)
    with pytest.raises(ValueError):
        run_plan(compile_config(raw), tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_resume_rejected_before_artifacts(tmp_path):
    with pytest.raises(ValueError, match="resume"):
        run_plan(compile_config(native_config()), tmp_path / "new", resume=True)
    assert not (tmp_path / "new").exists()


def test_budget_translates_actual_units_and_rejects_duplicate_authorities():
    raw = native_config()
    assert asdict(_budget(compile_config(raw)))["task_calls"] == 3
    raw["optimizer"]["budget"] = {"task_calls": 9}
    with pytest.raises(ValueError, match="duplicates"):
        _budget(compile_config(raw))


def test_budget_reservations_unknown_recovery_and_failures(tmp_path):
    path = tmp_path / "ledger.json"
    limits = BudgetSpec(solver_calls=2)
    ledger = BudgetLedger(limits, path=path)
    first = ledger.reserve("solver_calls", call_id="first")
    ledger.settle(first, outcome="unknown")
    ledger.settle(first, outcome="unknown")
    ledger = BudgetLedger(limits, path=path)
    second = ledger.reserve("solver_calls", call_id="second")
    assert ledger._used("solver_calls") == 2
    ledger.settle(first, outcome="failed")
    ledger.settle(second, outcome="complete")
    assert ledger.state["reserved"]["solver_calls"] == 0
    with pytest.raises(ValueError, match="exhausted"):
        ledger.reserve("solver_calls")
    with pytest.raises(ValueError, match="limits changed"):
        BudgetLedger(BudgetSpec(solver_calls=3), path=path)


def test_duplicate_reservation_never_overwrites_unknown_effect():
    ledger = BudgetLedger(BudgetSpec(solver_calls=5))
    ledger.reserve("solver_calls", call_id="a")
    before = copy.deepcopy(ledger.state)
    with pytest.raises(UnifiedSpecificationError, match="duplicate"):
        ledger.reserve("solver_calls", call_id="a")
    assert ledger.state == before


@pytest.mark.parametrize(
    "options", [{"engine": {"bogus": True}}, {"steps": "bad"}, {"batch_size": 0}]
)
def test_invalid_method_contract_rejected_before_native_execution(options, tmp_path):
    config = native_config()
    config["optimizer"] = options
    config["search"].pop("iterations")
    with pytest.raises((TypeError, ValueError)):
        run_plan(compile_config(config), tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_resume_setting_requires_explicit_resume_action(tmp_path):
    config = native_config()
    config["resume"] = {"enabled": True}
    with pytest.raises(ValueError, match="requires --resume"):
        run_plan(compile_config(config), tmp_path / "run")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("key", ["harness", "model", "benchmark", "proposer"])
def test_legacy_only_namespace_not_silently_ignored(key):
    config = native_config()
    config[key] = {"name": "ignored"}
    with pytest.raises(ValueError, match="Legacy-only"):
        compile_config(config)


def test_native_credential_environment_maps_remain_references():
    config = native_config()
    config["measurement"]["search"]["credential_env"] = {"api_key": "PUBLIC_MODEL_KEY"}
    _, prepared = prepare_plan(compile_config(config))
    assert prepared["search"]["credential_env"] == {"api_key": "PUBLIC_MODEL_KEY"}
    config["measurement"]["search"]["credential_env"]["api_key"] = "secret value"
    with pytest.raises(ValueError, match="environment references"):
        compile_config(config)


def test_duplicate_batch_controls_rejected():
    config = native_config()
    config["search"]["batch_size"] = 3
    config["optimizer"]["batch_size"] = 2
    with pytest.raises(ValueError, match="batch_size duplicates"):
        prepare_plan(compile_config(config))


def test_cli_added_declarations_cannot_evade_conflicts():
    config = native_config()
    config["search"].pop("iterations")
    config["optimizer"]["steps"] = 4
    plan = compile_config(config, overrides={"search.iterations": 9})
    with pytest.raises(ValueError, match="duplicates"):
        prepare_plan(plan)


def test_artifact_agent_cannot_override_declared_target():
    config = native_config()
    config["artifact"]["agent"] = {"name": "deepseek_harness", "version": "other", "config": {}}
    with pytest.raises(ValueError, match="artifact.agent"):
        prepare_plan(compile_config(config))


def test_explicit_completion_cap_reaches_solver_and_reflection():
    raw = native_config()
    raw["target"]["config"]["max_tokens"] = 10000
    raw["internal_models"]["reflection"]["max_tokens"] = 20000
    _, config = prepare_plan(compile_config(raw))
    assert config["artifact"]["agent"]["config"]["max_tokens"] == 789
    assert config["optimizer"]["reflection"]["max_tokens"] == 789


def test_target_credentials_reach_both_envelopes_and_conflicts_fail():
    raw = native_config()
    raw["target"]["model"]["api_key_env"] = "SOLVER_SECRET_ENV"
    _, config = prepare_plan(compile_config(raw))
    for authority in ("search", "promotion"):
        assert config[authority]["credential_env"] == {"api_key": "SOLVER_SECRET_ENV"}
    raw["measurement"]["search"]["credential_env"] = {"api_key": "OTHER_ENV"}
    with pytest.raises(ValueError, match="references conflict"):
        prepare_plan(compile_config(raw))


def test_legacy_delegation_preserves_output_and_resume(tmp_path, monkeypatch):
    from alphahebe.experiments import runner
    from alphahebe.experiments.config import read_yaml

    observed = []

    def run(spec, output, *, resume):
        observed.append((output, resume))
        output.mkdir(exist_ok=True)
        return {"result": {}, "spec_digest": "legacy"}

    monkeypatch.setattr(runner, "run_baseline", run)
    raw = read_yaml("configs/baselines/pi_qwen_gepa_ale.yaml")
    plan = compile_config(raw)
    assert run_plan(plan, tmp_path, resume=True)["spec_digest"] == "legacy"
    assert observed == [(tmp_path, True)]


@pytest.mark.parametrize("config_override", [{"model": "different"}, {"api_base": "http://other"}])
def test_direct_envelopes_use_canonical_frozen_target_guards(config_override):
    raw = native_config()
    raw["target"]["config"].update(config_override)
    with pytest.raises(ValueError, match="frozen inputs"):
        prepare_plan(compile_config(raw))
