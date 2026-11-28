"""Constructed generic multi-stage executions through both real tool entry points."""

import copy
from dataclasses import asdict

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.classification_search import compact_classification_feedback
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.evidence.changes import compare_execution_steps, component_mapping
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from tests.fixtures.strategy import choice_id

MAP = {
    "interpretation": {"files": ["a"], "services": ["stage-a"]},
    "judgment": {"files": ["b"], "services": ["stage-b"]},
}


class Files:
    def files(self, candidate):
        return dict(candidate)

    def candidate_digest(self, candidate):
        return digest(candidate)

    def rebuild(self, parent, files):
        assert set(parent) == set(files)
        return copy.deepcopy(files)


class Trials:
    def __init__(self):
        self.calls = []

    @property
    def trials_used(self):
        return len(self.calls)

    def run(self, candidate, *, candidate_id, parent_id, timeout_s, batch=None):
        self.calls.append((candidate_id, copy.deepcopy(candidate)))
        changed = candidate != {"a": "seed", "b": "seed"}
        revised = "revised" in candidate.values()
        tasks = batch.example_ids if batch else ("t0", "t1")
        rows = []
        for task in tasks:
            rows.append(
                {
                    "task_id": task,
                    "public_input": {"text": task},
                    "target": "selection-only-secret"
                    if batch and batch.split == "selection"
                    else "fixed",
                    "training_guidance": {"reason": "training only"},
                    "agreement": float(revised),
                    "executions": [
                        {
                            "prediction": "fixed" if revised else "wrong",
                            "evidence": {
                                "result": {"decision": "fixed" if revised else "wrong"},
                                "calls": [
                                    {
                                        "service": "stage-a",
                                        "status": "complete",
                                        "request": {"messages": ["actual input", candidate["a"]]},
                                        "response": {"interpreted": candidate["a"]},
                                    },
                                    {
                                        "service": "stage-b",
                                        "status": "complete",
                                        "request": {"input": candidate["a"]},
                                        "response_text": candidate["b"],
                                    },
                                ],
                            },
                        }
                    ],
                }
            )
        scores = [float(changed)] * len(tasks)
        data = {
            "examples": rows,
            "evidence_ids": [candidate_id + "/" + str(i) for i in range(len(rows))],
        }
        if batch:
            data.update(batch=asdict(batch), scores=scores)
        else:
            data["per_task"] = dict(zip(tasks, scores, strict=True))
        return SearchTrialFeedback(
            candidate_id, digest(candidate), float(changed), diagnostics=data
        )


class Session:
    identity = {"backend": "constructed-component-protocol"}

    def __init__(self, script):
        self.script = script

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.script({t.name: t.handler for t in tools})
        return OptimizerSessionResult("done", {}, (), self.identity)


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_diagnosis_alignment_and_actual_repair_comparison(ordered, method):
    if ordered:
        pytest.importorskip("gepa")
    runner = Trials()

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        if ordered:
            tools["select_strategy"](
                {"strategy_id": choice_id(method), "reason": "Controlled comparison"}
            )
            if method == "meta-harness":
                step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
            else:
                step = tools["begin_iteration"]({})
            refs = step["evidence"]["evidence_ids"]
        else:
            refs = tools["read_evidence"]({"candidate_id": "baseline"})["evidence_ids"]
        diag = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": refs,
                "finding": "Stage-a interpretation is wrong",
                "hypothesis": "Change interpretation",
                "proposed_change": "Change a",
                "validation_plan": "Compare actual intermediate responses",
            }
        )["diagnosis_id"]
        tools["record_repair_checks"](
            {
                "diagnosis_id": diag,
                "checks": [
                    {
                        "evidence_id": refs[0],
                        "kind": "repair",
                        "path": ["executions", "0", "prediction"],
                        "expected": "fixed",
                    }
                ],
            }
        )
        proposal = {
            "parent_id": "baseline",
            "diagnosis_id": diag,
            "rationale": "Repair interpretation",
            "files": {"a": "seed", "b": "improved"},
        }
        assert tools["propose_candidate"](proposal)["status"] == "rejected"
        assert len(tools["read_state"]({})["candidates"]) == 1
        tools["record_diagnosis_targets"](
            {
                "diagnosis_id": diag,
                "component_ids": ["interpretation"],
                "indirect_change_reason": "",
            }
        )
        assert tools["propose_candidate"](proposal)["status"] == "rejected"
        assert len(tools["read_state"]({})["candidates"]) == 1
        tools["record_diagnosis_targets"](
            {
                "diagnosis_id": diag,
                "component_ids": ["interpretation"],
                "indirect_change_reason": "Downstream handling could compensate for interpretation",
            }
        )
        source = tools["propose_candidate"](proposal)["candidate_id"]
        assert (
            tools["read_state"]({})["candidates"][source]["diagnosis_alignment"]["components"][
                "interpretation"
            ]["status"]
            == "indirect_explained"
        )
        assert (
            tools["record_diagnosis_targets"](
                {
                    "diagnosis_id": diag,
                    "component_ids": ["judgment"],
                    "indirect_change_reason": "",
                }
            )["status"]
            == "rejected"
        )
        # Independent outputs, not the scalar score, decide whether repair is needed.
        first = tools["evaluate_candidate"]({"candidate_id": source})
        assert first["hebe_acceptance"]["status"] == "repair_required"
        paired = tools["read_change_comparison"](
            {
                "candidate_id": source,
                "source": "repair",
                "occurrence_index": 0,
            }
        )
        assert paired["comparable"]
        assert "selection-only-secret" not in str(paired)
        assert (
            paired["before"]["executions"][0]["components"]["interpretation"][0]["request"][
                "messages"
            ][1]
            == "seed"
        )
        assert (
            paired["after"]["executions"][0]["components"]["judgment"][0]["outputs"][
                "response_text"
            ]
            == "improved"
        )
        revision = tools["revise_candidate"](
            {
                "candidate_id": source,
                "files": {"a": "revised", "b": "seed"},
                "rationale": "Change the originally diagnosed interpretation directly",
            }
        )["candidate_id"]
        tools["evaluate_candidate"]({"candidate_id": revision})
        paired = tools["read_change_comparison"](
            {
                "candidate_id": revision,
                "source": "repair",
                "occurrence_index": 0,
            }
        )
        assert paired["before"]["executions"][0]["prediction"] == "wrong"
        assert paired["after"]["executions"][0]["prediction"] == "fixed"
        assert "selection-only-secret" not in str(paired)
        if ordered:
            extra = tools["read_change_comparison"](
                {
                    "candidate_id": revision,
                    "source": "preservation",
                    "occurrence_index": 0,
                }
            )
            assert extra["comparable"]
        assert (
            tools["read_state"]({})["candidates"][revision]["hebe_acceptance"]["status"]
            == "released"
        )
        assert (
            tools["read_change_comparison"](
                {
                    "candidate_id": "baseline",
                    "source": "repair",
                    "occurrence_index": 0,
                }
            )["status"]
            == "rejected"
        )
        selected = revision
        tools["finish"]({"candidate_id": selected, "reason": "Measured improvement"})

    cfg = (
        GEPASearchConfig(
            ("t0", "t1", "t2"),
            ("t0", "t1"),
            2,
            module_selector="all",
            max_iterations=1,
            preservation_batch_size=1,
        )
        if ordered
        else None
    )
    optimizer = AgentWorkflowOptimizer(
        method="auto" if ordered else method,
        session=Session(script),
        artifact_adapter=Files(),
        objective="Improve a generic multi-stage target",
        component_map=MAP,
        max_repair_attempts=1,
        gepa_config=cfg,
    )
    result = optimizer.optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(12), run_trial=runner
    )
    assert (
        result.search_record["candidates"]["candidate-0002"]["diagnosis_alignment"]["components"][
            "interpretation"
        ]["status"]
        == "direct"
    )


def test_actual_inputs_are_opt_in_and_missing_is_not_reconstructed():
    runner = Trials()
    measured = runner.run({"a": "seed", "b": "seed"}, candidate_id="m", parent_id=None, timeout_s=1)
    # Supply original requests in the foreign input vocabulary.
    for row in measured.diagnostics["examples"]:
        for call in row["executions"][0]["evidence"]["calls"]:
            call["messages"] = ["supplied input"]
    default = compact_classification_feedback(measured)
    retained = compact_classification_feedback(measured, retain_call_inputs=True)
    assert "request" not in default["examples"][0]["executions"][0]["evidence"]["calls"][0]
    pair = compare_execution_steps(retained["examples"][0], retained["examples"][0], MAP)
    step = pair["before"]["executions"][0]["components"]["interpretation"][0]
    assert step["request"]["messages"] == ["supplied input"]
    absent = compare_execution_steps(default["examples"][0], default["examples"][0], MAP)
    assert (
        absent["before"]["executions"][0]["components"]["interpretation"][0]["input_status"]
        == "not_retained"
    )
    assert (
        "messages" in measured.diagnostics["examples"][0]["executions"][0]["evidence"]["calls"][0]
    )


@pytest.mark.parametrize(
    "entry", [[], {"files": [], "services": []}, {"files": ["a"], "services": ["x", "x"]}]
)
def test_invalid_component_map_fails_early(entry):
    with pytest.raises(ValueError):
        component_mapping({"component": entry})


def test_retained_request_is_not_an_output_repair_promise():
    from alphahebe.optimization.evidence.repair import bind_checks

    measured = Trials().run(
        {"a": "seed", "b": "seed"}, candidate_id="m", parent_id=None, timeout_s=1
    )
    with pytest.raises(ValueError, match="retained call inputs"):
        bind_checks(
            [
                {
                    "evidence_id": "m/0",
                    "kind": "repair",
                    "path": ["executions", "0", "evidence", "calls", "0", "request", "messages"],
                    "expected": [],
                }
            ],
            dict(measured.diagnostics),
            ["m/0"],
        )


def test_observation_only_component_does_not_grant_a_file():
    mapping = component_mapping({"readonly": {"files": [], "services": ["observed"]}})
    assert mapping["readonly"]["files"] == []


def test_out_of_scope_component_is_refused_before_session_or_model_call():
    runner = Trials()
    session = Session(lambda tools: pytest.fail("Unusable configuration reached the model"))
    optimizer = AgentWorkflowOptimizer(
        method="gepa",
        session=session,
        artifact_adapter=Files(),
        objective="Improve",
        component_map={"bad": {"files": ["protected"], "services": []}},
    )
    with pytest.raises(ValueError, match="outside the mutable"):
        optimizer.optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(2), run_trial=runner)
    assert not runner.calls


@pytest.mark.parametrize("failure", ["input", "target", "failed", "repeat_count"])
def test_changed_or_incomplete_execution_is_not_a_comparable_pair(failure):
    row = (
        Trials()
        .run({"a": "seed", "b": "seed"}, candidate_id="m", parent_id=None, timeout_s=1)
        .diagnostics["examples"][0]
    )
    new = copy.deepcopy(row)
    if failure == "input":
        new["public_input"] = {"text": "changed"}
    elif failure == "target":
        new["target"] = "changed"
    elif failure == "failed":
        new["executions"][0]["evidence"]["calls"][0]["status"] = "failed"
    else:
        new["executions"].append(copy.deepcopy(new["executions"][0]))
    assert not compare_execution_steps(row, new, MAP)["comparable"]


def test_duplicate_occurrence_uses_original_diagnosis_not_latest_parent_feedback():
    from types import SimpleNamespace

    from alphahebe.optimization.lifecycle.proposal.diagnosis import WorkflowDiagnosis
    from alphahebe.optimization.lifecycle.selection.workflow import WorkflowSearch

    row = (
        Trials()
        .run({"a": "seed", "b": "seed"}, candidate_id="m", parent_id=None, timeout_s=1)
        .diagnostics["examples"][0]
    )
    original = [copy.deepcopy(row), copy.deepcopy(row)]
    original[0]["executions"][0]["prediction"] = "first-original"
    original[1]["executions"][0]["prediction"] = "second-original"
    state = object.__new__(WorkflowSearch)
    state.diagnosis = WorkflowDiagnosis(state)
    state.owner = SimpleNamespace(component_map=MAP)
    state.rows = {"new": {"parent": "old", "diagnosis_alignment": {}}}
    state.repair_parent_observations = {"new": original}
    state.repair_observations = {"new": [copy.deepcopy(row), copy.deepcopy(row)]}
    state.feedback = {"old": {"examples": [{"target": "selection-secret"}]}}
    paired = state.diagnosis.read_change_comparison(
        {"candidate_id": "new", "source": "repair", "occurrence_index": 1}
    )
    assert paired["before"]["executions"][0]["prediction"] == "second-original"
    assert "selection-secret" not in str(paired)


@pytest.mark.parametrize("evidence", [[1, 2, 3], "observation", 7, True, None, {"metric": 2}])
def test_numeric_json_evidence_survives_public_change_comparison(evidence, tmp_path):
    from alphahebe.workflows.fixed.tasks.workflow import NumericTrials

    adapter = Files()
    runner = NumericTrials(
        [{"task_id": "a", "public_input": {"size": 1}}],
        execute=lambda candidate, public_input, **kwargs: {
            "score": float(candidate["solver.py"][-1]),
            "evidence": copy.deepcopy(evidence),
        },
        adapter=adapter,
        repeats=1,
        workers=1,
        receipts=tmp_path / "receipts",
        identity={"fixture": "generic-json-evidence"},
    )

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        diag = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Numeric score is one",
                "hypothesis": "The allowed edit raises the score",
                "proposed_change": "Change solver.py",
                "validation_plan": "Execute the same input",
            }
        )["diagnosis_id"]
        tools["record_diagnosis_targets"](
            {"diagnosis_id": diag, "component_ids": ["solver"], "indirect_change_reason": ""}
        )
        tools["record_repair_checks"](
            {
                "diagnosis_id": diag,
                "checks": [
                    {
                        "evidence_id": step["evidence"]["evidence_ids"][0],
                        "kind": "repair",
                        "path": ["executions", "0", "score"],
                        "expected": 2.0,
                    }
                ],
            }
        )
        name = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "diagnosis_id": diag,
                "files": {"solver.py": "x=2"},
                "rationale": "Test the measured numeric hypothesis",
            }
        )["candidate_id"]
        assert tools["evaluate_candidate"]({"candidate_id": name})["status"] == "evaluated"
        paired = tools["read_change_comparison"](
            {"candidate_id": name, "source": "repair", "occurrence_index": 0}
        )
        assert paired["comparable"]
        for side, expected in (("before", 1.0), ("after", 2.0)):
            observed = paired[side]["executions"][0]
            assert observed["evidence"] == evidence
            assert observed["score"] == expected
            assert "result" not in observed and "prediction" not in observed
            assert observed["components"] == {"solver": []}
            assert observed["unmapped_steps"] == []
        tools["finish"]({"candidate_id": name, "reason": "Independent numeric improvement"})

    result = AgentWorkflowOptimizer(
        method="meta-harness",
        session=Session(script),
        artifact_adapter=adapter,
        objective="Compare generic numeric observations",
        gepa_config=GEPASearchConfig(("a",), ("a",), 1, use_merge=False),
        component_map={"solver": {"files": ["solver.py"], "services": []}},
    ).optimize({"solver.py": "x=1"}, budget=TrialBudget(20), run_trial=runner)
    assert result.candidate_config == {"solver.py": "x=2"}


@pytest.mark.parametrize("calls", [None, 3, "unknown", {}, [None], [{"service": "stage-a"}, 2]])
def test_malformed_call_observations_are_preserved_without_claiming_complete_trace(calls):
    row = {
        "task_id": "a",
        "public_input": {"size": 1},
        "executions": [{"status": "complete", "evidence": {"calls": calls}}],
    }
    original = copy.deepcopy(row)
    paired = compare_execution_steps(row, row, MAP)
    assert not paired["comparable"]
    observed = paired["before"]["executions"][0]
    assert observed["evidence"] == {"calls": calls}
    assert "result" not in observed
    assert row == original
    observed["evidence"]["calls"] = "changed returned copy"
    assert row == original


def test_generic_call_service_value_does_not_crash_change_projection():
    row = {
        "task_id": "a",
        "public_input": {},
        "executions": [{"evidence": {"calls": [{"service": ["unrecognized"], "text": "seen"}]}}],
    }
    paired = compare_execution_steps(row, row, MAP)
    observed = paired["before"]["executions"][0]
    assert observed["evidence"] == row["executions"][0]["evidence"]
    assert observed["unmapped_steps"][0]["service"] == ["unrecognized"]
    assert observed["unmapped_steps"][0]["outputs"] == {"text": "seen"}
