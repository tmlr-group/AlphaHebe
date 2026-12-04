from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphahebe.workflows.baselines.unified import (
    BudgetLedger,
    CapabilityBlocked,
    UnifiedSpecificationError,
    compile_config,
    option_ledger,
    write_plan,
)


def textgrad_config() -> dict:
    return {
        "schema": "alphahebe.baseline-unified.v1",
        "method": "textgrad",
        "mode": "optimization",
        "target": {"harness": "pi", "runtime": "diana", "model": {"name": "qwen"}},
        "artifact": {"kind": "prompt", "prompt": "solve carefully"},
        "internal_models": {"reflection": {"name": "qwen"}},
        "search": {"iterations": 2, "batch_size": 2, "max_trials": 3},
        "measurement": {"search_samples": 1, "promotion_samples": 3},
        "budgets": {"reflection_calls": 4, "target_measurements": 12},
    }


def test_precedence_and_identity(tmp_path: Path):
    plan = compile_config(textgrad_config(), overrides={"search.iterations": 4})
    assert plan.search["iterations"] == 4
    write_plan(plan, tmp_path)
    resolved = json.loads((tmp_path / "resolved-plan.json").read_text())
    assert resolved["method"] == "textgrad"
    with pytest.raises(UnifiedSpecificationError):
        compile_config(textgrad_config(), overrides={"unknown.value": 1})


def test_capability_rejects_wrong_artifact():
    config = textgrad_config()
    config["artifact"] = {"kind": "source"}
    with pytest.raises(UnifiedSpecificationError, match="prompt"):
        compile_config(config)


def test_credentials_are_rejected_from_durable_config():
    config = textgrad_config()
    config["target"]["model"]["api_key"] = "secret"
    with pytest.raises(UnifiedSpecificationError, match="credential"):
        compile_config(config)


@pytest.mark.parametrize("enabled", [False, True])
def test_solver_budget_notice_is_a_boolean_policy_not_a_credential(enabled):
    config = textgrad_config()
    config["target"]["config"] = {"token_budget_notice": enabled}
    assert compile_config(config).target["config"]["token_budget_notice"] is enabled


@pytest.mark.parametrize("value", [0, 1, "true", "secret-value", {"token": "secret-value"}])
def test_solver_budget_notice_never_accepts_a_secret_or_untyped_value(value):
    config = textgrad_config()
    config["target"]["config"] = {"token_budget_notice": value}
    with pytest.raises(UnifiedSpecificationError, match="token_budget_notice must be boolean"):
        compile_config(config)


def test_budget_unknown_outcome_is_not_released(tmp_path: Path):
    plan = compile_config(textgrad_config())
    ledger = BudgetLedger(plan.budgets, path=tmp_path / "budget.json")
    call_id = ledger.reserve("target_measurements")
    ledger.settle(call_id, outcome="unknown")
    assert call_id in ledger.state["in_flight"]
    with pytest.raises(CapabilityBlocked):
        for _ in range(12):
            ledger.reserve("target_measurements")


def test_ledger_has_public_owners():
    keys = {entry["key"] for entry in option_ledger()}
    assert {
        "target.model",
        "measurement.promotion_samples",
        "training.preference_data",
    } <= keys


def test_prompt_methods_require_complete_native_configuration():
    from alphahebe.workflows.baselines.dispatch import prepare_plan

    plan = compile_config(textgrad_config())
    with pytest.raises(ValueError):
        prepare_plan(plan)


@pytest.mark.parametrize("value", ["best", "original"])
def test_math_solution_start_is_bound_to_plan_identity(value):
    config = textgrad_config()
    config["measurement"].update(solution_rounds=3, solution_start=value)
    plan = compile_config(config)
    assert plan.measurement["solution_start"] == value
    other = compile_config(
        config, overrides={"measurement.solution_start": "original" if value == "best" else "best"}
    )
    assert plan.identity != other.identity


@pytest.mark.parametrize("value", [None, True, "latest", "BEST", 1])
def test_math_solution_start_rejects_unknown_policy(value):
    config = textgrad_config()
    config["measurement"].update(solution_rounds=3, solution_start=value)
    with pytest.raises(UnifiedSpecificationError, match="solution_start"):
        compile_config(config)


def test_math_solution_start_requires_sequential_rounds():
    config = textgrad_config()
    config["measurement"]["solution_start"] = "best"
    with pytest.raises(UnifiedSpecificationError, match="solution_rounds"):
        compile_config(config)
