"""Batch execution failures retain exact artifacts and honest canonical state."""

import copy
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.controller import _MeteredSearchTrials
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.workflow import BatchAcceptance
from alphahebe.optimization.lifecycle.selection.workflow import WorkflowSearch
from alphahebe.runs import RunRepository
from alphahebe.runs.history import RunHistory, comparison_scope_id
from tests.unit.control.test_candidate_history import (
    REVISION,
    PythonCollector,
    make_adapter,
    seed,
)


class BatchPythonCollector(PythonCollector):
    """Execute retained public code; optionally inject a later delivery failure."""

    def __init__(self, adapter):
        super().__init__(adapter)
        self.fail_next_delivery = False

    def collect_batch(self, version, candidate_id, *, batch, timeout_s=None):
        evidence = self.collect(version, candidate_id, timeout_s=timeout_s)
        if self.fail_next_delivery:
            raise OSError("constructed batch delivery failure")
        return replace(
            evidence,
            rewards=tuple(evidence.score for _ in batch.example_ids),
            trajectory_refs=tuple(
                f"public-python://{candidate_id}/{index}"
                for index, _ in enumerate(batch.example_ids)
            ),
        )


def batch_history(tmp_path, code):
    repository = RunRepository(tmp_path / "history")
    adapter, policy = make_adapter(repository, "public")
    baseline = seed(repository, adapter, "public")
    collector = BatchPythonCollector(adapter)
    wrapped = RepositoryEvidenceCollector(
        collector,
        repository,
        run_id="public",
        authority="search",
        envelope={"runtime": "public-python-subprocess-v1"},
    )
    runner = _MeteredSearchTrials(
        incumbent_version=baseline,
        incumbent_config=adapter.read_config(baseline),
        adapter=adapter,
        search_collector=wrapped,
        budget=TrialBudget(3),
        mutation_policy=policy,
        repository=repository,
        run_id="public",
    )
    candidate = SourceTree(REVISION, {"solver.py": code.encode()})
    version = runner.register_candidate(candidate, candidate_id="child", parent_ids=("baseline",))

    def feedback(measured):
        return {
            **dict(measured.diagnostics),
            "examples": [
                {"task_id": task_id, "output": measured.score}
                for task_id in measured.diagnostics["batch"]["example_ids"]
            ],
        }

    state = SimpleNamespace(
        runner=runner,
        candidates={"baseline": adapter.read_config(baseline), "child": candidate},
        rows={
            "baseline": {"parent": None, "status": "evaluated", "version_id": baseline.version_id},
            "child": {
                "parent": "baseline",
                "status": "proposed",
                "version_id": version.version_id,
                "artifact_digest": version.artifact_digest,
            },
        },
        owner=SimpleNamespace(feedback=feedback, max_tool_calls=10, trial_timeout_s=5),
        measurements=[],
        fatal=None,
        selected=None,
        calls=0,
        event_sink=lambda event: None,
        events=[],
    )
    acceptance = BatchAcceptance(state)
    call = WorkflowSearch._guard(
        state,
        "evaluate_candidate",
        ["candidate_id"],
        lambda arguments: acceptance.measure(
            arguments["candidate_id"], "train", ("public-numeric-output",), "paired_comparison"
        ),
    )
    return repository, version, collector, state, call


def test_actual_failed_batch_candidate_is_not_reported_as_proposed(tmp_path):
    repository, version, collector, state, call = batch_history(
        tmp_path, "raise RuntimeError(123)\n"
    )
    with pytest.raises(subprocess.CalledProcessError):
        call({"candidate_id": "child"})
    assert len(collector.calls) == 1
    assert repository.list_executions("public")[-1].status == "failed"
    assert state.fatal is not None
    assert RunHistory(repository).version(version.version_id)["search_state"]["state"] == "failed"
    assert not state.measurements
    assert repository.load_payload(version.version_id)


def test_later_failed_batch_preserves_prior_measurement_and_observations(tmp_path):
    repository, version, collector, state, call = batch_history(tmp_path, "print(4)\n")
    first = call({"candidate_id": "child"})
    # The full-selection caller adopts its measured score after a successful batch.
    state.rows["child"].update(
        status="evaluated", score=first["score"], per_task={"public-numeric-output": first["score"]}
    )
    before_row = copy.deepcopy(state.rows["child"])
    before_measurements = copy.deepcopy(state.measurements)
    collector.fail_next_delivery = True
    with pytest.raises(OSError, match="constructed batch delivery failure"):
        call({"candidate_id": "child"})
    assert len(collector.calls) == 2
    assert state.fatal is not None
    assert state.measurements == before_measurements
    assert state.rows["child"] == {**before_row, "status": "failed"}
    history = RunHistory(repository)
    assert history.version(version.version_id)["search_state"]["state"] == "failed"
    executions = repository.list_executions("public")
    assert [execution.status for execution in executions] == ["complete", "failed"]
    scope = comparison_scope_id(executions[0].envelope)
    measurements = history.measurements("public", scope=scope)
    assert measurements[0]["score"] == 4
    assert measurements[1]["score"] is None
    assert history.performance("public", scope=scope)["best_version_id"] is None
