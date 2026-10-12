"""Actual pinned GEPA helpers with constructed measurements and repeated crashes."""

import copy
from dataclasses import asdict, replace

import pytest

from tests.alphahebe.optimizer.strategy_fixture import choice_id

pytest.importorskip("gepa")

from alphahebe._internal.json_file import digest
from alphahebe.methods.gepa.provenance import PIN, backend_identity
from alphahebe.optimizer.gepa import GEPASearchConfig, GEPAToolState
from alphahebe.optimizer.recovery import JournaledTrials, OptimizerRecovery
from alphahebe.optimizer.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.search import TrialBudget
from tests.alphahebe.optimizer.test_gepa_alignment import BatchTrials, Components


class NoModel:
    identity = {"backend": "constructed-gepa-recovery"}

    def run(self, *args, **kwargs):
        pytest.fail("Controller replay must not call a model")


def scoring(candidate, task):
    if task.startswith("selection"):
        if candidate["b"] == "meta":
            return 0.0 if task.endswith("0") else 1.0
        if candidate["a"] != "seed":
            return 1.0 if task.endswith("0") else 0.0
        return 0.5
    return {"seed": 0.1, "improved": 0.4, "revised": 0.6}[candidate["a"]] + (
        0.2 if candidate["b"] == "meta" else 0
    )


class RestorableBatches(BatchTrials):
    def __init__(self):
        super().__init__(scoring)
        self.executions = []

    def run(self, candidate, **kwargs):
        self.executions.append(kwargs["candidate_id"])
        feedback = super().run(candidate, **kwargs)
        details = copy.deepcopy(feedback.diagnostics)
        for example in details["examples"]:
            example.update(
                public_input={"text": "constructed shared input"},
                output="fixed" if candidate["a"] == "revised" else "wrong",
            )
        return replace(feedback, diagnostics=details)

    def restore_trial(self, candidate, *, feedback, candidate_id, parent_id, timeout_s, batch):
        assert feedback.candidate_id == candidate_id
        assert feedback.artifact_digest == digest(candidate)
        assert digest(feedback.diagnostics["batch"]) == digest(asdict(batch))
        self.calls.append((copy.deepcopy(candidate), batch, candidate_id, parent_id))
        return feedback


def controller(path):
    owner = AgentWorkflowOptimizer(
        method="auto",
        session=NoModel(),
        artifact_adapter=Components(),
        objective="Exercise exact GEPA recovery without a model",
        seed=19,
        max_repair_attempts=1,
        gepa_config=GEPASearchConfig(
            tuple(f"train-{i}" for i in range(7)),
            ("selection-0", "selection-1"),
            reflection_minibatch_size=2,
            module_selector="all",
            use_merge=False,
            max_iterations=3,
        ),
    )
    recovery = OptimizerRecovery(
        SearchJournal(path, {}, resume=path.exists()),
        {"fixture": "actual-pinned-gepa", "backend": backend_identity()},
    )
    runner = RestorableBatches()
    state = GEPAToolState(
        owner,
        {"a": "seed", "b": "seed"},
        TrialBudget(30),
        JournaledTrials(runner, owner.adapter, recovery.trials),
    )
    recovery.restore(state)
    return recovery, state, runner


def callbacks(recovery, state):
    return {tool.name: tool.handler for tool in recovery.tools(state)}


def diagnosis(tools, step):
    return tools["record_diagnosis"](
        {
            "candidate_id": step["parent"],
            "evidence_ids": step["evidence"]["evidence_ids"],
            "finding": "Constructed wrong training output",
            "hypothesis": "Revise the selected components",
            "proposed_change": "Revise generic instructions",
            "validation_plan": "Compare the paired training outputs",
        }
    )["diagnosis_id"]


def begin_repair(recovery, state):
    tools = callbacks(recovery, state)
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    tools["select_strategy"]({"strategy_id": choice_id("gepa"), "reason": "Start native selection"})
    step = tools["begin_iteration"]({})
    diagnosis_id = diagnosis(tools, step)
    tools["record_repair_checks"](
        {
            "diagnosis_id": diagnosis_id,
            "checks": [
                {
                    "evidence_id": step["evidence"]["evidence_ids"][0],
                    "kind": "repair",
                    "path": ["output"],
                    "expected": "fixed",
                }
            ],
        }
    )
    name = tools["propose_candidate"](
        {
            "parent_id": step["parent"],
            "files": {"a": "improved", "b": "seed"},
            "diagnosis_id": diagnosis_id,
            "rationale": "First measured repair attempt",
        }
    )["candidate_id"]
    return name


def finish_repair_and_switch(recovery, state, source):
    tools = callbacks(recovery, state)
    revised = tools["revise_candidate"](
        {
            "candidate_id": source,
            "files": {"a": "revised", "b": "seed"},
            "rationale": "Address the measured failed repair",
        }
    )["candidate_id"]
    assert tools["evaluate_candidate"]({"candidate_id": revised})["status"] == "evaluated"
    tools["select_strategy"](
        {"strategy_id": choice_id("meta-harness"), "reason": "Try the complementary rule"}
    )
    step = tools["begin_parent_iteration"]({"parent_id": revised})
    diagnosis_id = diagnosis(tools, step)
    name = tools["propose_candidate"](
        {
            "parent_id": revised,
            "files": {"a": "revised", "b": "meta"},
            "diagnosis_id": diagnosis_id,
            "rationale": "Measure a complementary component",
        }
    )["candidate_id"]
    assert tools["evaluate_candidate"]({"candidate_id": name})["status"] == "evaluated"
    tools["select_strategy"](
        {"strategy_id": choice_id("gepa"), "reason": "Resume Pareto parent sampling"}
    )
    return tools["begin_iteration"]({})


def state_snapshot(state):
    return {
        "record": digest(state.record()),
        "pending": copy.deepcopy(state.pending),
        "rng": state.rng.getstate(),
        "sampler": copy.deepcopy(
            {key: value for key, value in vars(state.sampler).items() if key != "rng"}
        ),
        "component_cursor": copy.deepcopy(state.component_cursor),
        "trials_used": state.runner.trials_used,
    }


def test_actual_gepa_replay_keeps_rng_batch_repair_method_switch_and_budget(tmp_path, monkeypatch):
    assert backend_identity()["commit"] == PIN
    reference, uninterrupted, reference_runner = controller(tmp_path / "reference.json")
    source = begin_repair(reference, uninterrupted)
    reference_tools = callbacks(reference, uninterrupted)
    assert (
        reference_tools["evaluate_candidate"]({"candidate_id": source})["status"]
        == "repair_required"
    )
    expected_pending_repair = state_snapshot(uninterrupted)
    expected_next = finish_repair_and_switch(reference, uninterrupted, source)
    expected_final = state_snapshot(uninterrupted)

    path = tmp_path / "interrupted.json"
    recovery, state, first_runner = controller(path)
    assert begin_repair(recovery, state) == source

    def interrupted_receipt(index, result):
        raise OSError("Constructed crash after measurement, before tool receipt")

    with monkeypatch.context() as patch:
        patch.setattr(recovery.checkpoint, "complete_operation", interrupted_receipt)
        with pytest.raises(OSError, match="before tool receipt"):
            callbacks(recovery, state)["evaluate_candidate"]({"candidate_id": source})
    assert recovery.checkpoint.operations[-1]["status"] == "pending"

    recovery, state, first_resume_runner = controller(path)
    assert state_snapshot(state) == expected_pending_repair
    assert not first_resume_runner.executions
    assert recovery.checkpoint.operations[-1]["status"] == "complete"
    recovery, state, second_resume_runner = controller(path)
    assert state_snapshot(state) == expected_pending_repair
    assert not second_resume_runner.executions
    assert finish_repair_and_switch(recovery, state, source) == expected_next
    assert state_snapshot(state) == expected_final
    assert first_runner.executions + second_resume_runner.executions == reference_runner.executions


def test_missing_measurement_journal_cannot_repeat_completed_gepa_trials(tmp_path, monkeypatch):
    path = tmp_path / "method.json"
    recovery, state, runner = controller(path)
    callbacks(recovery, state)["evaluate_candidate"]({"candidate_id": "baseline"})
    assert runner.executions == ["measurement-000000"]
    recovery.trials.path.unlink()

    def forbidden_measurement(*args, **kwargs):
        pytest.fail("Missing measurement history must not authorize another evaluation")

    monkeypatch.setattr(RestorableBatches, "run", forbidden_measurement)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        controller(path)


@pytest.mark.parametrize("compound", [False, True])
def test_completed_gepa_operation_with_old_trial_prefix_cannot_dispatch(
    tmp_path, monkeypatch, compound
):
    path = tmp_path / "method.json"
    recovery, state, _ = controller(path)
    source = begin_repair(recovery, state) if compound else "baseline"
    previous_trials = recovery.trials.path.read_bytes()
    callbacks(recovery, state)["evaluate_candidate"]({"candidate_id": source})
    assert recovery.checkpoint.operations[-1]["status"] == "complete"
    completed_operations = recovery.checkpoint.path.read_bytes()
    recovery.trials.path.write_bytes(previous_trials)

    def forbidden_measurement(*args, **kwargs):
        pytest.fail("A committed operation cannot repeat a missing measurement")

    monkeypatch.setattr(RestorableBatches, "run", forbidden_measurement)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="missing a committed measurement receipt"):
            controller(path)
        assert recovery.trials.path.read_bytes() == previous_trials
        assert recovery.checkpoint.path.read_bytes() == completed_operations


def test_pending_gepa_operation_can_dispatch_only_its_undispatched_measurement(tmp_path):
    path = tmp_path / "method.json"
    recovery, _, original_runner = controller(path)
    recovery.checkpoint.begin_operation(
        {"name": "evaluate_candidate", "arguments": {"candidate_id": "baseline"}}
    )
    assert not original_runner.executions

    recovered, state, resumed_runner = controller(path)
    assert resumed_runner.executions == ["measurement-000000"]
    assert recovered.checkpoint.operations[-1]["status"] == "complete"
    expected = state_snapshot(state)
    _, again, second_runner = controller(path)
    assert not second_runner.executions
    assert state_snapshot(again) == expected


def test_old_gepa_tool_checkpoint_cannot_ignore_newer_batch_receipts(tmp_path, monkeypatch):
    path = tmp_path / "method.json"
    recovery, state, _ = controller(path)
    source = begin_repair(recovery, state)
    previous_checkpoint = recovery.checkpoint.path.read_bytes()
    callbacks(recovery, state)["evaluate_candidate"]({"candidate_id": source})
    completed_trials = recovery.trials.path.read_bytes()
    recovery.checkpoint.path.write_bytes(previous_checkpoint)

    def forbidden_measurement(*args, **kwargs):
        pytest.fail("Unmatched batch receipts must not authorize a new measurement")

    monkeypatch.setattr(RestorableBatches, "run", forbidden_measurement)
    for _ in range(2):
        with pytest.raises(ValueError, match="calls outside its tool checkpoint"):
            controller(path)
        assert recovery.checkpoint.path.read_bytes() == previous_checkpoint
        assert recovery.trials.path.read_bytes() == completed_trials
