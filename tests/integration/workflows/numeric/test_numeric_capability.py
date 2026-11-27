"""The decision catalog exposes the existing numeric admission contract."""

import json
from dataclasses import replace

import pytest

from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.optimization.control.improvement.contracts import (
    DataReference,
    ImprovementBudget,
    ImprovementPlan,
    ValidationPlan,
)
from alphahebe.optimization.control.improvement.tools import ImproverToolBackend
from alphahebe.runs import RunRepository
from alphahebe.workflows.numeric.adaptive import NumericImprovementJobs
from alphahebe.workflows.numeric.jobs import NumericJobs
from alphahebe.workflows.numeric.objective import configuration_adapter


class Admitted(Exception):
    """Stop at the actual durable reservation boundary without dispatching."""


@pytest.fixture
def capability(tmp_path, monkeypatch):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("campaign", {})
    parent = configuration_adapter(repository, "campaign").seed(
        {"name": "numeric-demo", "version": "1", "config": {"x": 0}}
    )
    jobs = NumericJobs(repository, tmp_path / "jobs")
    optimizer = PiOptimizerConfig(
        provider="local",
        model="fixture",
        api_key_env="ALPHAHEBE_TEST_LOCAL_KEY",
        base_url="http://127.0.0.1:1/v1",
        isolate_process_group=False,
        timeout_seconds=600,
    )
    store = NumericImprovementJobs(jobs, optimizer)
    observed = []

    def reserve(**kwargs):
        observed.append(kwargs)
        raise Admitted

    monkeypatch.setattr(repository, "reserve_job", reserve)
    plan = ImprovementPlan(
        parent.version_id,
        "improve_harness",
        "Evaluate the declared numeric capability",
        evidence_refs=(parent.version_id,),
        method="numeric-configuration",
        configuration={"seed": 0, "timeout_seconds": 600},
        budget=ImprovementBudget(
            improver_calls=1,
            optimizer_calls=1,
            target_measurements=9,
            wall_seconds=600,
            training_steps=0,
        ),
        validation=ValidationPlan("objective", {"direction": "minimize", "comparison": "strict"}),
    )
    return store, plan, observed


@pytest.mark.parametrize("session_timeout,request_timeout", [(600, 300), (120.5, 17.25)])
def test_catalog_discloses_valid_numeric_plan_before_submission(
    capability, tmp_path, session_timeout, request_timeout
):
    store, plan, observed = capability
    store = NumericImprovementJobs(
        store.jobs,
        replace(
            store.optimizer,
            timeout_seconds=session_timeout,
            request_timeout_seconds=request_timeout,
        ),
    )
    backend = ImproverToolBackend(
        "campaign", object(), store, store, tmp_path / "tools", plan.budget
    )
    visible = json.loads(json.dumps(backend.call("capabilities", {})))
    schema = visible["capabilities"][0]["configuration_schema"]
    seed_schema = dict(schema["properties"]["seed"])
    assert "Reproducibility control" in seed_schema.pop("description")
    assert seed_schema == {"type": "integer", "minimum": 0}
    timeout_schema = dict(schema["properties"]["timeout_seconds"])
    timeout_detail = timeout_schema.pop("description")
    assert timeout_schema == {
        "type": "number",
        "exclusiveMinimum": 0,
        "maximum": 600,
    }
    assert "whole owned numeric job" in timeout_detail
    assert "separate 30-second per-measurement timeout" in timeout_detail
    assert "budget.wall_seconds alone does not extend" in timeout_detail
    assert f"session timeout_seconds={session_timeout!r}" in timeout_detail
    assert f"request_timeout_seconds={request_timeout!r}" in timeout_detail
    assert "not duration estimates, required minima or selected job deadlines" in timeout_detail
    detail = schema["description"]
    for term in (
        "improve_harness",
        "parent_version_id",
        "evidence_refs",
        "data_refs",
        '"measurement": "objective"',
        '"direction": "minimize"',
        '"comparison": "strict"',
        "improver_calls >= 1",
        "optimizer_calls >= 1",
        "target_measurements >= 9",
        "wall_seconds >= timeout_seconds",
        "training_steps",
        "retain",
        "stop",
    ):
        assert term in detail
    assert "x=2" not in detail and "config.x" not in detail
    assert "x=2" not in json.dumps(schema) and "config.x" not in json.dumps(schema)
    with pytest.raises(Admitted):
        store.submit(plan, "job", "campaign")
    assert len(observed) == 1
    assert observed[0]["request_digest"] == plan.request_digest
    assert observed[0]["plan_digest"] == plan.digest
    assert observed[0]["inputs"]["timeout_seconds"] == plan.configuration["timeout_seconds"]


@pytest.mark.parametrize(
    "change",
    [
        {"configuration": {"seed": 0, "timeout_seconds": 600, "extra": True}},
        {"configuration": {"seed": -1, "timeout_seconds": 600}},
        {"configuration": {"seed": 0, "timeout_seconds": 601}},
        {"data_refs": (DataReference("unexpected", "dataset"),)},
        {"evidence_refs": ("unrelated",)},
        {
            "validation": ValidationPlan(
                "objective", {"direction": "maximize", "comparison": "strict"}
            )
        },
        {"validation": ValidationPlan("objective", {"direction": "minimize"})},
        {
            "budget": ImprovementBudget(
                1, 600, target_measurements=8, optimizer_calls=1, training_steps=0
            )
        },
        {
            "budget": ImprovementBudget(
                1, 600, target_measurements=9, optimizer_calls=0, training_steps=0
            )
        },
        {
            "budget": ImprovementBudget(
                1, 599, target_measurements=9, optimizer_calls=1, training_steps=0
            )
        },
        {
            "budget": ImprovementBudget(
                1, 600, target_measurements=9, optimizer_calls=1, training_steps=1
            )
        },
    ],
)
def test_disclosed_contract_does_not_relax_invalid_plan_refusal(capability, change):
    store, plan, observed = capability
    with pytest.raises(ValueError):
        store.submit(replace(plan, **change), "job", "campaign")
    assert observed == []
    assert store.jobs.repository.list_jobs("campaign") == ()
