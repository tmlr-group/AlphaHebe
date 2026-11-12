from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphahebe.experiments.unified import (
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


def test_prompt_methods_require_real_target_harness():
    from alphahebe.experiments.dispatch import _context

    plan = compile_config(textgrad_config())
    with pytest.raises(CapabilityBlocked, match="real target-harness"):
        _context(plan, {})
