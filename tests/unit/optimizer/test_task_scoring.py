"""Execute constructed source candidates through configurable measured search."""

import copy
from dataclasses import asdict

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts import RevisionSearchConfig, TrialBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig
from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal


def source(value):
    return {"solver.py": f"def solve():\n    return {value!r}\n"}


class SourceAdapter:
    def files(self, candidate):
        return dict(candidate)

    def candidate_digest(self, candidate):
        return digest(candidate)

    def rebuild(self, parent, files):
        assert set(parent) == set(files)
        return dict(files)


class SourceTrials:
    def __init__(self):
        self.calls = []
        self.restored = []
        self.extra_parent_calls = 0

    @property
    def trials_used(self):
        return len(self.calls) + len(self.restored)

    def run(self, candidate, *, candidate_id, parent_id, timeout_s, batch):
        namespace = {}
        exec(compile(candidate["solver.py"], "solver.py", "exec"), namespace)
        value = float(namespace["solve"]())
        scores = [value for _ in batch.example_ids]
        if batch.split == "train" and batch.example_ids == ("extra",) and value == 50:
            self.extra_parent_calls += 1
            scores = [10 if self.extra_parent_calls == 1 else 90]
        self.calls.append((copy.deepcopy(candidate), batch, candidate_id, parent_id))
        return SearchTrialFeedback(
            candidate_id,
            digest(candidate),
            sum(scores) / len(scores),
            diagnostics={
                "batch": asdict(batch),
                "scores": scores,
                "evidence_ids": [f"{candidate_id}/{i}" for i in range(len(scores))],
                "examples": [
                    {"task_id": task, "public_input": {"task": task}, "status": "complete"}
                    for task in batch.example_ids
                ],
            },
        )

    def restore_trial(self, candidate, *, feedback, candidate_id, parent_id, timeout_s, batch):
        assert feedback.candidate_id == candidate_id
        assert feedback.artifact_digest == digest(candidate)
        assert digest(feedback.diagnostics["batch"]) == digest(asdict(batch))
        assert feedback.score == sum(feedback.diagnostics["scores"]) / len(batch.example_ids)
        self.restored.append((copy.deepcopy(candidate), batch, candidate_id, parent_id))
        return feedback


class Session:
    identity = {"backend": "constructed-source-runtime"}

    def __init__(self, script):
        self.script = script

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.script({tool.name: tool.handler for tool in tools})
        return OptimizerSessionResult("done", {}, (), self.identity)


def proposal(tools, step, value):
    diagnosis = tools["record_diagnosis"](
        {
            "candidate_id": step["parent"],
            "evidence_ids": step["evidence"]["evidence_ids"],
            "finding": "Measured numeric objective can improve",
            "hypothesis": "Change solver parameter",
            "proposed_change": "Change solver.py",
            "validation_plan": "Run same task with source candidate",
        }
    )["diagnosis_id"]
    return tools["propose_candidate"](
        {
            "parent_id": step["parent"],
            "files": source(value),
            "diagnosis_id": diagnosis,
            "rationale": "Measured hypothesis",
        }
    )["candidate_id"]


def revision(tools, candidate, value):
    return tools["revise_candidate"](
        {
            "candidate_id": candidate,
            "files": source(value),
            "rationale": "Continue the configured measured numeric search",
        }
    )["candidate_id"]


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_single_task_numeric_full_chain_can_select_earliest_best(method, direction):
    if method == "gepa":
        pytest.importorskip("gepa")
    values = [10, 80, 70, 60] if direction == "maximize" else [90, 20, 30, 40]
    runner = SourceTrials()

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = (
            tools["begin_iteration"]({})
            if method == "gepa"
            else tools["begin_parent_iteration"]({"parent_id": "baseline"})
        )
        candidate = proposal(tools, step, values[1])
        result = tools["evaluate_candidate"]({"candidate_id": candidate})
        assert result["status"] == "repair_required"
        assert result["search_score"]["repair_fraction"] is None
        assert result["preservation_audit"]["status"] == "not_run"
        acceptance = result["repair_acceptance"]
        assert acceptance["status"] == "unverified"
        assert acceptance["repair_observation_count"] == 0
        assert "No repair checks were declared" in acceptance["next_action"]
        used = runner.trials_used
        unavailable = tools["read_repair_evidence"](
            {"candidate_id": candidate, "occurrence_index": 0}
        )
        assert unavailable["status"] == "rejected"
        assert "count=0" in unavailable["error"]
        assert "Do not repeat" in unavailable["error"]
        assert "example" not in unavailable
        # This feedback does not retroactively authorize more observations or
        # let the agent skip the outstanding measured revision chain.
        diagnosis_id = tools["read_state"]({})["candidates"][candidate]["diagnosis_id"]
        late = tools["record_repair_checks"]({"diagnosis_id": diagnosis_id, "checks": []})
        assert late["status"] == "rejected" and "before proposing" in late["error"]
        assert tools["begin_iteration"]({})["status"] == "rejected"
        assert runner.trials_used == used
        for value in values[2:]:
            candidate = revision(tools, candidate, value)
            result = tools["evaluate_candidate"]({"candidate_id": candidate})
            assert result["repair_acceptance"]["repair_observation_count"] == 0
        assert result["search_selection"]["selected"] == "candidate-0001"
        assert tools["begin_iteration"]({})["reason"] == "max_iterations"

    result = AgentWorkflowOptimizer(
        method=method,
        session=Session(script),
        artifact_adapter=SourceAdapter(),
        objective=f"{direction} constructed continuous solver output",
        search_config=RevisionSearchConfig("sequential-repair", 2),
        scoring_config=ScoringConfig(quality_direction=direction),
        termination_mode="controller",
        gepa_config=GEPASearchConfig(("only",), ("only",), 1, use_merge=False, max_iterations=1),
    ).optimize(source(values[0]), budget=TrialBudget(6), run_trial=runner)
    assert result.candidate_config == source(values[1])
    record = result.search_record
    assert record["selected"] == "candidate-0001"
    assert record["candidates"]["candidate-0001"]["score"] == values[1]
    assert len([m for m in record["measurements"] if m["phase"] == "paired_comparison"]) == 3
    assert len(runner.calls) == 6


def test_direct_meta_harness_does_not_import_native_gepa(monkeypatch):
    def unavailable():
        pytest.fail("Meta-Harness must not request optional native GEPA helpers")

    monkeypatch.setattr(
        "alphahebe.optimization.lifecycle.selection._policy_backend.native_helpers", unavailable
    )

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        candidate = proposal(tools, tools["begin_parent_iteration"]({"parent_id": "baseline"}), 80)
        assert tools["evaluate_candidate"]({"candidate_id": candidate})["admission"]["accepted"]
        tools["finish"]({"candidate_id": candidate, "reason": "Better measured numeric output"})

    result = AgentWorkflowOptimizer(
        method="meta-harness",
        session=Session(script),
        artifact_adapter=SourceAdapter(),
        objective="Improve",
        scoring_config=ScoringConfig(),
        gepa_config=GEPASearchConfig(("only",), ("only",), 1, use_merge=False),
    ).optimize(source(10), budget=TrialBudget(4), run_trial=SourceTrials())
    assert result.candidate_config == source(80)


def test_stochastic_original_extra_baseline_is_frozen_across_interrupted_replay(tmp_path):
    path = tmp_path / "search.json"
    runner = SourceTrials()
    first_result = {}

    def initial(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        candidate = proposal(tools, step, 70)
        first_result.update(tools["evaluate_candidate"]({"candidate_id": candidate}))
        raise KeyboardInterrupt("Constructed interruption after measured first draft")

    def finish(tools):
        candidate = revision(tools, "candidate-0001", 60)
        measured = tools["evaluate_candidate"]({"candidate_id": candidate})
        assert measured["preservation_audit"]["cases"][0]["before_score"] == 10
        parent_score = measured["search_selection"]["parent_score"]
        assert parent_score["extra_before_quality"] == 10
        assert measured["search_selection"]["selected"] == "candidate-0001"
        assert (
            tools["begin_parent_iteration"]({"parent_id": "baseline"})["reason"] == "max_iterations"
        )

    def owner(script, resume=False):
        return AgentWorkflowOptimizer(
            method="meta-harness",
            session=Session(script),
            artifact_adapter=SourceAdapter(),
            objective="Improve numeric objective with frozen extra reference",
            journal=SearchJournal(path, {"fixture": "numeric-extra"}, resume=resume),
            search_config=RevisionSearchConfig("sequential-repair", 1),
            scoring_config=ScoringConfig(
                quality_bounds=(0, 100),
                extra_weight=1,
                extra_mode="quality-improvement",
                extra_quality_bounds=(0, 100),
            ),
            termination_mode="controller",
            gepa_config=GEPASearchConfig(
                ("diagnostic", "extra"),
                ("selection",),
                1,
                use_merge=False,
                max_iterations=1,
                preservation_batch_size=1,
            ),
        )

    # Choose a seed whose first Meta batch is diagnostic; audit then uses extra.
    import random

    seed = 0
    while True:
        tasks = ["diagnostic", "extra"]
        random.Random(f"{seed}:meta-batch:0").shuffle(tasks)
        if tasks[0] == "diagnostic":
            break
        seed += 1
    first = owner(initial)
    first.seed = seed
    with pytest.raises(KeyboardInterrupt):
        first.optimize(source(50), budget=TrialBudget(12), run_trial=runner)
    assert runner.extra_parent_calls == 1
    runner = SourceTrials()
    runner.extra_parent_calls = 1
    resumed = owner(finish, resume=True)
    resumed.seed = seed
    result = resumed.optimize(source(50), budget=TrialBudget(12), run_trial=runner)
    assert result.candidate_config == source(70)
    assert runner.extra_parent_calls == 1
    audits = [
        m for m in result.search_record["measurements"] if m["phase"] == "preservation_parent"
    ]
    assert len(audits) == 1
    assert audits[0]["feedback"]["score"] == 10
    assert (
        result.search_record["iterations"][0]["parent_search_score"]["extra_before_quality"] == 10
    )


def test_required_repair_checks_rejected_before_candidate_execution():
    runner = SourceTrials()

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        diagnosis = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Failure",
                "hypothesis": "Repair",
                "proposed_change": "solver",
                "validation_plan": "Run",
            }
        )["diagnosis_id"]
        result = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": source(70),
                "diagnosis_id": diagnosis,
                "rationale": "Repair hypothesis",
            }
        )
        assert result["status"] == "rejected"
        assert "Declare repair checks" in result["error"]
        assert len(runner.calls) == 2
        raise KeyboardInterrupt("Constructed stop after validation refusal")

    owner = AgentWorkflowOptimizer(
        method="meta-harness",
        session=Session(script),
        artifact_adapter=SourceAdapter(),
        objective="Repair",
        search_config=RevisionSearchConfig("sequential-repair", 1),
        scoring_config=ScoringConfig(quality_bounds=(0, 100), repair_weight=1),
        gepa_config=GEPASearchConfig(("only",), ("only",), 1, use_merge=False),
    )
    with pytest.raises(KeyboardInterrupt):
        owner.optimize(source(50), budget=TrialBudget(5), run_trial=runner)
