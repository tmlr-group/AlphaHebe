"""Legacy artifact ports cannot bypass failed registration or hide repair lineage."""

from types import SimpleNamespace

import pytest

from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.integrations.bindings.source_search import SourceFileAdapter
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.controller import _MeteredSearchTrials
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.workflow import BatchAcceptance
from alphahebe.optimization.lifecycle.proposal.history import CandidateHistory
from alphahebe.optimization.lifecycle.proposal.mutation import BatchMutation
from alphahebe.optimization.lifecycle.selection.workflow import WorkflowSearch
from alphahebe.runs import IntegrityError, RunRepository
from alphahebe.runs.history import RunHistory
from tests.unit.control.test_batch_candidate_history import BatchPythonCollector
from tests.unit.control.test_candidate_history import REVISION, make_adapter, seed


class LegacyAdapter:
    """Implement the existing artifact port, without rich registration support."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        if name == "register_workflow":
            raise AttributeError(name)
        return getattr(self.adapter, name)


def legacy_history(tmp_path):
    repository = RunRepository(tmp_path / "history")
    adapter, policy = make_adapter(repository, "public")
    baseline = seed(repository, adapter, "public")
    return repository, adapter, policy, baseline


def test_failed_merge_registration_cannot_fall_back_to_single_parent_execution(tmp_path):
    repository, adapter, policy, baseline = legacy_history(tmp_path)
    collector = BatchPythonCollector(adapter)
    wrapped = RepositoryEvidenceCollector(
        collector,
        repository,
        run_id="public",
        authority="search",
        envelope={"runtime": "public-python"},
    )
    runner = _MeteredSearchTrials(
        incumbent_version=baseline,
        incumbent_config=adapter.read_config(baseline),
        adapter=LegacyAdapter(adapter),
        search_collector=wrapped,
        budget=TrialBudget(5),
        mutation_policy=policy,
        repository=repository,
        run_id="public",
    )
    one = SourceTree(REVISION, {"solver.py": b"print(1)\n"})
    two = SourceTree(REVISION, {"solver.py": b"print(2)\n"})
    for name, candidate in (("one", one), ("two", two)):
        runner.register_candidate(candidate, candidate_id=name, parent_ids=("baseline",))
        runner.run(candidate, candidate_id=name, artifact_candidate_id=name)
    files = SourceFileAdapter(adapter.materializer)
    candidates = {"baseline": adapter.read_config(baseline), "one": one, "two": two}
    rows = {
        name: {
            "parent": None if name == "baseline" else "baseline",
            "status": "evaluated",
            "files": files.files(candidate),
            "artifact_digest": files.candidate_digest(candidate),
            "measurement_label": name,
        }
        for name, candidate in candidates.items()
    }
    state = SimpleNamespace(
        runner=runner,
        candidates=candidates,
        rows=rows,
        owner=SimpleNamespace(adapter=files, max_tool_calls=10, trial_timeout_s=5),
        strategy=SimpleNamespace(identity={}),
        strategy_id="fixture",
        pending={"parents": ["one", "two"], "kind": "merge"},
        component_cursor={"one": 0, "two": 0},
        fatal=None,
        selected=None,
        calls=0,
        event_sink=lambda event: None,
        events=[],
        measurements=[],
    )
    propose = WorkflowSearch._guard(
        state,
        "begin_iteration",
        {},
        lambda arguments: BatchMutation(state).merge("one", {"solver.py": "print(3)\n"}),
    )
    with pytest.raises(ValueError, match="multi-parent"):
        propose({})
    assert state.fatal is not None
    failed_name = state.pending["candidate_id"]
    assert state.rows[failed_name]["status"] == "failed"
    assert "version_id" not in state.rows[failed_name]
    evaluate = WorkflowSearch._guard(
        state,
        "evaluate_candidate",
        {"candidate_id": {}},
        lambda arguments: BatchAcceptance(state).measure(
            arguments["candidate_id"], "train", ("fixture",), "paired"
        ),
    )
    with pytest.raises(RuntimeError, match="failed controlled operation"):
        evaluate({"candidate_id": failed_name})
    assert len(collector.calls) == 2
    assert len(repository.list_executions("public")) == 2
    assert len(repository.list_versions("public")) == 3


def test_legacy_repair_details_are_joined_into_the_version_view(tmp_path):
    repository, adapter, policy, baseline = legacy_history(tmp_path)
    history = CandidateHistory(repository, "public", LegacyAdapter(adapter), baseline, policy)
    first = history.register(
        SourceTree(REVISION, {"solver.py": b"print(1)\n"}),
        candidate_id="one",
        parent_ids=("baseline",),
    )
    repaired = history.register(
        SourceTree(REVISION, {"solver.py": b"print(2)\n"}),
        candidate_id="repair",
        parent_ids=("baseline",),
        repair_of="one",
    )
    view = RunHistory(repository).version(repaired.version_id)
    assert view["repair_of"] == first.version_id
    assert view["version"]["parent_version_ids"] == (baseline.version_id,)
    assert RunHistory(repository).inspect("public")["versions"][-1]["repair_of"] == first.version_id


def test_conflicting_canonical_legacy_repair_details_fail_closed(tmp_path):
    repository, adapter, policy, baseline = legacy_history(tmp_path)
    history = CandidateHistory(repository, "public", LegacyAdapter(adapter), baseline, policy)
    history.register(
        SourceTree(REVISION, {"solver.py": b"print(1)\n"}),
        candidate_id="one",
        parent_ids=("baseline",),
    )
    repaired = history.register(
        SourceTree(REVISION, {"solver.py": b"print(2)\n"}),
        candidate_id="repair",
        parent_ids=("baseline",),
        repair_of="one",
    )
    repository.record_attempt(
        run_id="public",
        method_id="candidate-history",
        status="proposed",
        parent_version_ids=(baseline.version_id,),
        proposal={"version_id": repaired.version_id, "repair_of": baseline.version_id},
        method_candidate_id="repair",
        idempotency_key="conflicting-legacy-repair",
    )
    with pytest.raises(IntegrityError):
        RunHistory(repository).version(repaired.version_id)
