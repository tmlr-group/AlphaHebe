"""Constructed failures exercising actual controller replay, not model quality."""

import copy
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

import alphahebe
from alphahebe._internal.json_file import digest
from alphahebe.optimization.lifecycle.continuation import JournaledTrials
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.runs.search_journal import SearchJournal
from tests.unit.optimizer.test_workflow import Trials, complete, diagnosis, optimize


class RestorableTrials(Trials):
    def __init__(self):
        super().__init__()
        self.executions = []

    def run(self, candidate, **kwargs):
        self.executions.append(kwargs["candidate_id"])
        return super().run(candidate, **kwargs)

    def restore_trial(self, candidate, *, feedback, candidate_id, parent_id, timeout_s):
        assert digest(candidate) == feedback.artifact_digest
        assert candidate_id == feedback.candidate_id
        self.calls.append((candidate_id, parent_id, copy.deepcopy(candidate), timeout_s))
        return feedback


def propose(tools):
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    diag = diagnosis(tools)
    return tools["propose_candidate"](
        {
            "parent_id": "baseline",
            "files": {"prompt.txt": "improved"},
            "diagnosis_id": diag,
            "rationale": "Repair the measured failure",
        }
    )["candidate_id"]


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_resume_keeps_proposal_and_reuses_baseline(tmp_path, method):
    path = tmp_path / "method.json"
    identity = {"fixture": "constructed"}
    first_runner = RestorableTrials()

    def interrupted(tools):
        assert propose(tools) == "candidate-0001"
        raise TimeoutError("Constructed session interruption")

    with pytest.raises(TimeoutError):
        optimize(
            interrupted, method=method, trials=first_runner, journal=SearchJournal(path, identity)
        )
    resumed_runner = RestorableTrials()

    def continued(tools):
        state = tools["read_state"]({})
        assert set(state["candidates"]) == {"baseline", "candidate-0001"}
        assert state["candidates"]["candidate-0001"]["status"] == "proposed"
        assert state["budget"]["trials_used"] == 1
        tools["evaluate_candidate"]({"candidate_id": "candidate-0001"})
        tools["finish"]({"candidate_id": "candidate-0001", "reason": "Measured improvement"})

    result, _, _ = optimize(
        continued,
        method=method,
        trials=resumed_runner,
        journal=SearchJournal(path, identity, resume=True),
    )
    assert result.candidate_config == {"prompt.txt": "improved"}
    assert first_runner.executions == ["baseline"]
    assert resumed_runner.executions == ["candidate-0001"]
    assert resumed_runner.trials_used == 2
    assert result.search_record["candidates"]["candidate-0001"]["parent"] == "baseline"
    assert result.search_record["diagnoses"]["diagnosis-0001"]


def test_uncertain_trial_without_receipt_is_not_repeated_or_scored(tmp_path):
    from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
    from tests.unit.optimizer.test_workflow import Files, ScriptedSession

    class FailingTrials(RestorableTrials):
        def run(self, candidate, **kwargs):
            super().run(candidate, **kwargs)
            raise TimeoutError("External call result is unknown")

    path = tmp_path / "method.json"
    with pytest.raises(TimeoutError):
        optimize(complete, trials=FailingTrials(), journal=SearchJournal(path, {}))
    trials = RestorableTrials()
    session = ScriptedSession(lambda _: pytest.fail("Do not call model before reconciliation"))
    optimizer = AgentWorkflowOptimizer(
        method="gepa",
        session=session,
        artifact_adapter=Files(),
        objective="Improve reward",
        journal=SearchJournal(path, {}, resume=True),
    )
    from alphahebe.optimization.lifecycle.contracts import TrialBudget

    with pytest.raises(RuntimeError, match="unresolved"):
        optimizer.optimize({"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=trials)
    assert not trials.executions
    assert session.calls == 0
    assert json.loads(path.read_text())["state"]["calls"][0]["status"] == "pending"


def test_measurement_pending_reconciles_only_a_verified_owner_receipt(tmp_path):
    from tests.unit.optimizer.test_workflow import Files

    original = RestorableTrials()
    feedback = original.run(
        {"prompt.txt": "baseline"},
        candidate_id="baseline",
        parent_id=None,
        timeout_s=180,
    )
    request = {
        "artifact_digest": feedback.artifact_digest,
        "candidate_id": "baseline",
        "parent_id": None,
        "timeout_s": 180,
    }
    path = tmp_path / "trials.json"
    journal = SearchJournal(path, {})
    with pytest.raises(TimeoutError):
        journal.call(request, lambda: (_ for _ in ()).throw(TimeoutError()))

    class Owner(RestorableTrials):
        def reconcile_trial(self, candidate, **kwargs):
            assert digest(candidate) == feedback.artifact_digest
            return feedback

    owner = Owner()
    recovered = JournaledTrials(owner, Files(), SearchJournal(path, {}, resume=True)).run(
        {"prompt.txt": "baseline"},
        candidate_id="baseline",
        parent_id=None,
        timeout_s=180,
    )
    assert asdict(recovered) == asdict(feedback)
    assert owner.trials_used == 1
    assert not owner.executions


def test_process_exit_after_candidate_commit_can_resume(tmp_path):
    path = tmp_path / "method.json"
    script = """
import os, runpy, sys, types
from pathlib import Path
import alphahebe
from alphahebe.runs.search_journal import SearchJournal
# Give the standalone fixture only its test namespace, without putting the
# checkout on sys.path and accidentally shadowing an installed Hebe wheel.
assert Path(alphahebe.__file__).resolve() == Path(sys.argv[3]).resolve()
tests = types.ModuleType("tests")
tests.__path__ = [str(Path(sys.argv[2]).parents[2])]
sys.modules["tests"] = tests
fixture = runpy.run_path(sys.argv[2])
def interrupted(tools):
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    name = tools["propose_candidate"]({
        "parent_id": "baseline",
        "files": {"prompt.txt": "improved"},
        "diagnosis_id": fixture["diagnosis"](tools),
        "rationale": "Repair the measured failure",
    })["candidate_id"]
    assert name == "candidate-0001"
    os._exit(73)
fixture["optimize"](
    interrupted, trials=fixture["Trials"](), journal=SearchJournal(Path(sys.argv[1]), {})
)
"""
    child = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(path),
            str(Path(__file__).with_name("test_workflow.py")),
            str(alphahebe.__file__),
        ],
        timeout=30,
    )
    assert child.returncode == 73
    trials = RestorableTrials()

    def continued(tools):
        assert tools["read_state"]({})["candidates"]["candidate-0001"]["status"] == "proposed"
        tools["evaluate_candidate"]({"candidate_id": "candidate-0001"})
        tools["finish"]({"candidate_id": "candidate-0001", "reason": "Measured improvement"})

    result, _, _ = optimize(continued, trials=trials, journal=SearchJournal(path, {}, resume=True))
    assert result.search_record["selected"] == "candidate-0001"
    assert trials.executions == ["candidate-0001"]


def test_unacknowledged_tool_result_survives_two_interrupted_resumes(tmp_path):
    from alphahebe.optimization.lifecycle.contracts import TrialBudget
    from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
    from tests.unit.optimizer.test_workflow import Files

    path = tmp_path / "method.json"

    class Runtime:
        identity = {"backend": "constructed-durable-runtime"}

        def __init__(self, failure):
            self.failure = failure

        def run_durable(self, prompt, *, tools, checkpoint, on_checkpoint, **kwargs):
            callbacks = {tool.name: tool.handler for tool in tools}
            if checkpoint is None:
                checkpoint = {"phase": "awaiting-baseline"}
            on_checkpoint(copy.deepcopy(checkpoint))
            if self.failure == "before_ack":
                callbacks["evaluate_candidate"]({"candidate_id": "baseline"})
                raise TimeoutError("Lost ACK")
            if self.failure == "during_restore":
                raise TimeoutError("Interrupted before receipt replay")
            baseline = callbacks["evaluate_candidate"]({"candidate_id": "baseline"})
            assert baseline["score"] == 0
            diag = diagnosis(callbacks)
            name = callbacks["propose_candidate"](
                {
                    "parent_id": "baseline",
                    "files": {"prompt.txt": "improved"},
                    "diagnosis_id": diag,
                    "rationale": "Measured repair",
                }
            )["candidate_id"]
            callbacks["evaluate_candidate"]({"candidate_id": name})
            callbacks["finish"]({"candidate_id": name, "reason": "Measured improvement"})
            return OptimizerSessionResult("done", {}, (), self.identity)

    for index, failure in enumerate(("before_ack", "during_restore", None)):
        trials = RestorableTrials()
        optimizer = AgentWorkflowOptimizer(
            method="gepa",
            session=Runtime(failure),
            artifact_adapter=Files(),
            objective="Improve reward",
            journal=SearchJournal(path, {}, resume=index > 0),
        )
        if failure:
            with pytest.raises(TimeoutError):
                optimizer.optimize(
                    {"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=trials
                )
            checkpoint = json.loads(path.with_suffix(".checkpoint.json").read_text())["state"]
            assert checkpoint["session_checkpoint"]["controller_cursor"] == 0
            assert trials.executions == (["baseline"] if index == 0 else [])
        else:
            result = optimizer.optimize(
                {"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=trials
            )
            assert result.search_record["selected"] == "candidate-0001"
            assert trials.executions == ["candidate-0001"]


def test_transient_model_interruption_continues_without_repeating_completed_tool(tmp_path):
    from alphahebe.optimization.lifecycle.contracts import TrialBudget
    from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionInterrupted
    from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
    from tests.unit.optimizer.test_workflow import Files

    class FlakyRuntime:
        identity = {"backend": "constructed-transient-runtime"}

        def __init__(self):
            self.attempts = 0

        def run_durable(self, prompt, *, tools, checkpoint, on_checkpoint, **kwargs):
            self.attempts += 1
            callbacks = {tool.name: tool.handler for tool in tools}
            on_checkpoint(checkpoint or {"phase": "baseline-intent"})
            callbacks["evaluate_candidate"]({"candidate_id": "baseline"})
            if self.attempts == 1:
                raise OptimizerSessionInterrupted("Constructed transport disconnect before ACK")
            diag = diagnosis(callbacks)
            name = callbacks["propose_candidate"](
                {
                    "parent_id": "baseline",
                    "files": {"prompt.txt": "improved"},
                    "diagnosis_id": diag,
                    "rationale": "Measured repair",
                }
            )["candidate_id"]
            callbacks["evaluate_candidate"]({"candidate_id": name})
            callbacks["finish"]({"candidate_id": name, "reason": "Measured improvement"})
            return OptimizerSessionResult("done", {}, (), self.identity)

    runtime, runner = FlakyRuntime(), RestorableTrials()
    optimizer = AgentWorkflowOptimizer(
        method="gepa",
        session=runtime,
        artifact_adapter=Files(),
        objective="Improve reward",
        journal=SearchJournal(tmp_path / "method.json", {}),
    )
    result = optimizer.optimize({"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=runner)
    assert result.search_record["selected"] == "candidate-0001"
    assert result.search_record["session_restarts"]["count"] == 1
    assert runtime.attempts == 2
    assert runner.executions == ["baseline", "candidate-0001"]


@pytest.mark.parametrize("error_type", [TimeoutError, "runtime-interruption"])
def test_unfinished_tool_never_retries_against_partially_changed_state(tmp_path, error_type):
    from alphahebe.optimization.lifecycle.contracts import TrialBudget
    from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionInterrupted
    from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
    from tests.unit.optimizer.test_workflow import Files

    error_type = OptimizerSessionInterrupted if error_type == "runtime-interruption" else error_type

    class InterruptedAdapter(Files):
        def __init__(self):
            self.rebuilds = 0

        def rebuild(self, parent, files):
            self.rebuilds += 1
            raise error_type("Constructed tool failure after a local side effect")

    class Runtime:
        identity = {"backend": "constructed-tool-timeout-runtime"}

        def __init__(self):
            self.attempts = 0

        def run_durable(self, prompt, *, tools, checkpoint, on_checkpoint, **kwargs):
            self.attempts += 1
            on_checkpoint(checkpoint or {"phase": "starting"})
            propose({tool.name: tool.handler for tool in tools})
            pytest.fail("An unfinished tool cannot produce a successful session")

    runtime, adapter, runner = Runtime(), InterruptedAdapter(), RestorableTrials()
    path = tmp_path / "method.json"
    optimizer = AgentWorkflowOptimizer(
        method="gepa",
        session=runtime,
        artifact_adapter=adapter,
        objective="Improve reward",
        journal=SearchJournal(path, {}),
    )
    with pytest.raises(error_type):
        optimizer.optimize({"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=runner)
    assert runtime.attempts == adapter.rebuilds == 1
    assert runner.executions == ["baseline"]
    operations = json.loads(path.with_suffix(".checkpoint.json").read_text())["state"]["operations"]
    assert operations[-1]["status"] == "pending"
