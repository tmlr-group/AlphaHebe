"""Actual pinned GEPA helpers with constructed measurements and repeated crashes."""

import copy
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import alphahebe
from tests.fixtures.strategy import choice_id

pytest.importorskip("gepa")

from alphahebe._internal.json_file import digest
from alphahebe.integrations.providers.gepa_provenance import PIN, backend_identity
from alphahebe.optimization.lifecycle.continuation import JournaledTrials, OptimizerRecovery
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.selection.batched import BatchToolState
from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal
from tests.unit.optimizer.test_gepa_alignment import BatchTrials, Components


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
    state = BatchToolState(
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


def test_merge_receipt_resumes_across_python_hash_seeds(tmp_path):
    script = """
import os, runpy, sys, types
from pathlib import Path
# Select the same own-repository provider as the parent, even from a temporary cwd.
sys.path.insert(0, str(Path(sys.argv[3]).resolve().parents[1]))
import alphahebe
from alphahebe.runs.search_journal import SearchJournal
assert Path(alphahebe.__file__).resolve() == Path(sys.argv[3]).resolve()
tests = types.ModuleType("tests")
tests.__path__ = [str(Path(sys.argv[2]).parents[2])]
sys.modules["tests"] = tests
fixture = runpy.run_path(sys.argv[2])
class AuditedTrials(fixture["BatchTrials"]):
    def __init__(self):
        super().__init__()
        self.executions = []
    def run(self, candidate, **kwargs):
        self.executions.append(kwargs["candidate_id"])
        return super().run(candidate, **kwargs)
trials = AuditedTrials()
def session(tools):
    if sys.argv[4] == "first":
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        for _ in ("a", "b"):
            step = tools["begin_iteration"]({})
            name = fixture["propose"](tools, step)
            tools["evaluate_candidate"]({"candidate_id": name})
        assert tools["begin_iteration"]({})["kind"] == "merge"
        os._exit(73)
    state = tools["read_state"]({})
    name = state["pending"]["candidate_id"]
    tools["evaluate_candidate"]({"candidate_id": name})
    tools["finish"]({"candidate_id": name, "reason": "Best measured candidate"})
result, _ = fixture["run"](
    session, runner=trials,
    journal=SearchJournal(Path(sys.argv[1]), {}, resume=sys.argv[4] == "resume")
)
assert result.candidate_config == {"a": "improved", "b": "improved"}
assert len(trials.executions) == 2, trials.executions
"""
    for mode, seed, expected_exit in (("first", "1", 73), ("resume", "2", 0)):
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(tmp_path / "method.json"),
                str(Path(__file__).with_name("test_gepa_alignment.py")),
                str(alphahebe.__file__),
                mode,
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert child.returncode == expected_exit, child.stdout + child.stderr


def test_merge_component_choices_are_stable_across_python_hash_seeds(tmp_path):
    script = """
import json, runpy, sys, types
from pathlib import Path
# Select the same own-repository provider as the parent, even from a temporary cwd.
sys.path.insert(0, str(Path(sys.argv[2]).resolve().parents[1]))
import alphahebe
from alphahebe._internal.json_file import digest
from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
from alphahebe.optimization.lifecycle.selection.batched import BatchToolState
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.optimization.lifecycle.contracts import TrialBudget
assert Path(alphahebe.__file__).resolve() == Path(sys.argv[2]).resolve()
tests = types.ModuleType("tests")
tests.__path__ = [str(Path(sys.argv[1]).parents[2])]
sys.modules["tests"] = tests
fixture = runpy.run_path(sys.argv[1])
choices = []
for seed in range(8):
    owner = AgentWorkflowOptimizer(
        method="gepa", session=None, artifact_adapter=fixture["Components"](),
        objective="Merge conflicting and complementary components", seed=seed,
        gepa_config=GEPASearchConfig(("train",), tuple(map(str, range(6))), 1),
    )
    baseline = {key: "seed" for key in ("a", "b", "c", "d")}
    state = BatchToolState(owner, baseline, TrialBudget(20), fixture["BatchTrials"]())
    files = [baseline, {"a": "changed", "b": "seed", "c": "first", "d": "first"},
             {"a": "seed", "b": "changed", "c": "second", "d": "second"}]
    for index, candidate in enumerate(files):
        name = "baseline" if index == 0 else f"candidate-{index:04d}"
        state.candidates[name] = candidate
        state.component_cursor[name] = 0
        state.rows[name] = {
            "files": candidate, "artifact_digest": digest(candidate), "status": "evaluated",
            "parent": "baseline" if index else None, "parents": ["baseline"] if index else [],
            "score": 0.5,
            "per_task": {str(i): (0.5 if index == 0 else float((i < 3) == (index == 1)))
                         for i in range(6)},
        }
        state.accepted.append(name)
    merged = state._merge_step()
    assert merged["kind"] == "merge", merged
    choices.append({"files": state.rows[merged["candidate_id"]]["files"],
                    "batch": merged["batch"]})
assert any(choice["files"]["c"] != choice["files"]["d"] for choice in choices)
print(json.dumps(choices, sort_keys=True))
"""
    outputs = []
    for seed in ("1", "2", "3", "4"):
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(Path(__file__).with_name("test_gepa_alignment.py")),
                str(alphahebe.__file__),
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        outputs.append(child.stdout)
    assert len(set(outputs)) == 1, outputs
