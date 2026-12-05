"""Basic search semantics, lineage, bounded mutation and resume contracts."""

import hashlib
from dataclasses import asdict

import pytest

from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.bindings.source_search import SourceFileAdapter
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.evidence.search import SearchNoSubmission
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal
from alphahebe.runs.search_journal import SearchJournal


def adapter():
    return SourceFileAdapter(
        SourceWorkspaceMaterializer(
            "a" * 40,
            SourceMutationPolicy(frozenset({SourceSelector("candidate.ts", "replace_file")})),
        )
    )


class Trials:
    def __init__(self, port):
        self.port, self.trials_used, self.parents = port, 0, []

    def run(self, candidate, *, candidate_id, parent_id=None):
        self.parents.append(parent_id)
        self.trials_used += 1
        return SearchTrialFeedback(
            candidate_id,
            self.port.candidate_digest(candidate),
            float(self.trials_used),
            diagnostics={"per_task": {"a": self.trials_used, "b": 4 - self.trials_used}},
        )


class Proposer:
    identity = {"provider": "fixture"}

    def __init__(self):
        self.requests = []

    def propose(self, request):
        self.requests.append(asdict(request))
        parent = "baseline" if request.iteration == 1 else "iteration-000001"
        return CodeProposal(
            parent, {"candidate.ts": f"export const n={request.iteration};"}, "Increase n", {}
        )


def test_history_frontier_parent_choice_and_replay(tmp_path):
    port, proposer = adapter(), Proposer()
    baseline = SourceTree("a" * 40, {"candidate.ts": b"export const n=0;"})
    journal_path = tmp_path / "journal.json"
    identity = {"revision": baseline.revision, "iterations": 2}
    trials = Trials(port)
    result = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=proposer,
        objective="improve",
        iterations=2,
        journal=SearchJournal(journal_path, identity),
    ).optimize(baseline, budget=TrialBudget(3), run_trial=trials)
    assert trials.parents == [None, "baseline", "iteration-000001"]
    assert result.search_record["best"] == "iteration-000002"
    assert result.search_record["frontier"]["a"]["candidate"] == "iteration-000002"
    assert result.search_record["frontier"]["b"]["candidate"] == "baseline"
    assert set(proposer.requests[1]["population"]) == {"baseline", "iteration-000001"}
    resumed = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=proposer,
        objective="improve",
        iterations=2,
        journal=SearchJournal(journal_path, identity, resume=True),
    ).optimize(baseline, budget=TrialBudget(3), run_trial=Trials(port))
    assert len(proposer.requests) == 2
    assert resumed == result


def test_no_submission_does_not_rank_or_stop_search():
    port = adapter()

    class BaselineProposer(Proposer):
        def propose(self, request):
            proposal = super().propose(request)
            return CodeProposal("baseline", proposal.files, proposal.rationale, {})

    def feedback(trial):
        if trial.candidate_id == "iteration-000001":
            raise SearchNoSubmission("No official score")
        return {}

    proposer = BaselineProposer()
    trials = Trials(port)
    baseline = SourceTree("a" * 40, {"candidate.ts": b"export const n=0;"})
    result = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=proposer,
        objective="improve",
        iterations=2,
        feedback=feedback,
    ).optimize(baseline, budget=TrialBudget(3), run_trial=trials)
    assert trials.trials_used == 3
    assert proposer.requests[1]["population"] == {"baseline": {"candidate.ts": "export const n=0;"}}
    missed = proposer.requests[1]["observations"][-1]
    assert missed["status"] == "no_submission"
    assert "score" not in missed
    assert missed["feedback"]["reason"] == "No official score"
    assert result.search_record["best"] == "iteration-000002"


def test_insufficient_budget_never_calls_proposer():
    proposer = Proposer()
    with pytest.raises(ValueError, match="baseline"):
        MetaHarnessOptimizer(artifact_adapter=adapter(), proposer=proposer, objective="x").optimize(
            None, budget=TrialBudget(1), run_trial=Trials(adapter())
        )
    assert not proposer.requests


@pytest.mark.parametrize(
    "files",
    [{"../outside": "x"}, {"candidate.ts": 4}, {"candidate.ts": "seed", "fixed.txt": "changed"}],
)
def test_file_proposals_cannot_escape_policy(files):
    baseline = SourceTree("a" * 40, {"candidate.ts": b"seed", "fixed.txt": b"fixed"})
    with pytest.raises((ValueError, TypeError, PermissionError)):
        adapter().rebuild(baseline, files)
    assert (
        hashlib.sha256(baseline.files["fixed.txt"]).hexdigest()
        == hashlib.sha256(b"fixed").hexdigest()
    )


def test_pending_dispatch_and_changed_identity_fail_closed(tmp_path):
    path = tmp_path / "state.json"
    journal = SearchJournal(path, {"model": "one"})

    def interrupted():
        raise RuntimeError("disconnected after dispatch")

    with pytest.raises(RuntimeError):
        journal.call({"call": 1}, interrupted)
    with pytest.raises(ValueError, match="identity"):
        SearchJournal(path, {"model": "two"}, resume=True)
    resumed = SearchJournal(path, {"model": "one"}, resume=True)
    with pytest.raises(RuntimeError, match="refusing"):
        resumed.call({"call": 1}, lambda: pytest.fail("must not repeat pending call"))


def test_journal_results_do_not_alias_durable_state(tmp_path):
    journal = SearchJournal(tmp_path / "journal.json", {})
    result = journal.call({"request": 1}, lambda: {"nested": {"value": 1}})
    result["nested"]["value"] = object()
    journal.call({"request": 2}, lambda: {"next": True})
    replay = SearchJournal(journal.path, {}, resume=True)
    assert replay.call({"request": 1}, lambda: None) == {"nested": {"value": 1}}


def test_proposer_projection_excludes_protected_and_fixed_source():
    baseline = SourceTree(
        "a" * 40,
        {"candidate.ts": b"seed", "heldout-data.json": b"SECRET", "runtime.txt": b"fixed"},
    )
    port = adapter()
    assert port.files(baseline) == {"candidate.ts": "seed"}
    child = port.rebuild(baseline, {"candidate.ts": "improved"})
    assert child.files["heldout-data.json"] == b"SECRET"
    assert child.files["runtime.txt"] == b"fixed"


def test_proposer_unknown_parent_is_rejected_before_candidate_evaluation():
    class UnknownParent(Proposer):
        def propose(self, request):
            return CodeProposal("not-evaluated", {"candidate.ts": "changed"}, "hypothesis", {})

    port = adapter()
    trials = Trials(port)
    result = MetaHarnessOptimizer(
        artifact_adapter=port, proposer=UnknownParent(), objective="x"
    ).optimize(
        SourceTree("a" * 40, {"candidate.ts": b"seed"}),
        budget=TrialBudget(2),
        run_trial=trials,
    )
    assert trials.trials_used == 1
    assert result.search_record["best"] == "baseline"
    assert "unknown parent" in result.search_record["observations"][-1]["rejection_reason"]


def test_mock_no_effect_is_unscored_feedback_and_does_not_replay(tmp_path):
    port = adapter()
    baseline = SourceTree("a" * 40, {"candidate.ts": b"seed"})
    checked = []

    class RepairingProposer:
        identity = {"provider": "fixture"}

        def propose(self, request):
            if request.iteration == 1:
                return CodeProposal("baseline", {"candidate.ts": "inert"}, "Try hook", {})
            assert set(request.population) == {"baseline"}
            row = request.observations[-1]
            assert row["status"] == "rejected" and "score" not in row
            assert row["rejection_reason"] == "Mock request unchanged"
            return CodeProposal("baseline", {"candidate.ts": "active"}, "Repair hook", {})

    def check(parent, candidate):
        assert parent == baseline
        checked.append(candidate.files["candidate.ts"])
        return "Mock request unchanged" if checked[-1] == b"inert" else None

    path = tmp_path / "journal.json"
    previous = None
    for resume in (False, True):
        trials = Trials(port)
        result = MetaHarnessOptimizer(
            artifact_adapter=port,
            proposer=RepairingProposer(),
            objective="improve",
            iterations=2,
            candidate_check=check,
            journal=SearchJournal(path, {}, resume=resume),
        ).optimize(baseline, budget=TrialBudget(3), run_trial=trials)
        assert trials.trials_used == 2
        assert trials.parents == [None, "baseline"]
        if resume:
            assert result == previous
        previous = result
    assert checked == [b"inert", b"active"]


@pytest.mark.parametrize(
    "invalid_files,reason",
    [
        ({"candidate.py": "def broken(:"}, "invalid Python source"),
        ({"candidate.py": "n = 0\n"}, "did not change"),
        ({"../escape.py": "n = 1"}, "exact allowlisted"),
        ({"candidate.py": 3}, "UTF-8 text"),
    ],
)
def test_rejected_mutation_is_feedback_and_resume_preserves_history(
    tmp_path, invalid_files, reason
):
    port = SourceFileAdapter(
        SourceWorkspaceMaterializer(
            "a" * 40,
            SourceMutationPolicy(frozenset({SourceSelector("candidate.py", "replace_file")})),
        )
    )
    baseline = SourceTree("a" * 40, {"candidate.py": b"n = 0\n"})

    class RepairingProposer:
        identity = {"provider": "fixture"}

        def __init__(self):
            self.requests = []

        def propose(self, request):
            self.requests.append(request)
            if request.iteration == 1:
                return CodeProposal("baseline", invalid_files, "First hypothesis", {})
            assert set(request.population) == {"baseline"}
            assert request.frontier["best"] == "baseline"
            assert {row["candidate"] for row in request.frontier["per_task"].values()} == {
                "baseline"
            }
            rejection = request.observations[-1]
            assert rejection["status"] == "rejected"
            assert rejection["rationale"] == "First hypothesis"
            assert reason in rejection["rejection_reason"]
            return CodeProposal("baseline", {"candidate.py": "n = 2\n"}, "Repair hypothesis", {})

    proposer = RepairingProposer()
    journal_path = tmp_path / "journal.json"
    trials = Trials(port)
    result = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=proposer,
        objective="improve",
        iterations=2,
        journal=SearchJournal(journal_path, {}),
    ).optimize(baseline, budget=TrialBudget(3), run_trial=trials)
    assert trials.trials_used == 2
    assert trials.parents == [None, "baseline"]
    assert result.search_record["best"] == "iteration-000002"
    assert result.search_record["observations"][-1]["rationale"] == "Repair hypothesis"
    recorded = journal_path.read_bytes()
    resumed = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=proposer,
        objective="improve",
        iterations=2,
        journal=SearchJournal(journal_path, {}, resume=True),
    ).optimize(baseline, budget=TrialBudget(3), run_trial=Trials(port))
    assert resumed == result
    assert len(proposer.requests) == 2
    assert journal_path.read_bytes() == recorded


@pytest.mark.parametrize(
    "failure", [OSError("storage failed"), RuntimeError("dispatch unresolved")]
)
def test_infrastructure_failure_is_not_a_rejected_proposal(failure):
    port, proposer = adapter(), Proposer()

    class BrokenTrials(Trials):
        def run(self, candidate, *, candidate_id, parent_id=None):
            if parent_id is not None:
                raise failure
            return super().run(candidate, candidate_id=candidate_id, parent_id=parent_id)

    with pytest.raises(type(failure), match=str(failure)):
        MetaHarnessOptimizer(
            artifact_adapter=port, proposer=proposer, objective="improve", iterations=2
        ).optimize(
            SourceTree("a" * 40, {"candidate.ts": b"seed"}),
            budget=TrialBudget(3),
            run_trial=BrokenTrials(port),
        )
    assert len(proposer.requests) == 1


def test_candidate_effect_infrastructure_failure_is_not_proposer_observation():
    port, proposer = adapter(), Proposer()
    trials = Trials(port)

    def unavailable(parent, candidate):
        raise OSError("candidate preflight runtime unavailable")

    with pytest.raises(OSError, match="preflight runtime unavailable"):
        MetaHarnessOptimizer(
            artifact_adapter=port,
            proposer=proposer,
            objective="improve",
            iterations=2,
            candidate_check=unavailable,
        ).optimize(
            SourceTree("a" * 40, {"candidate.ts": b"seed"}),
            budget=TrialBudget(3),
            run_trial=trials,
        )
    assert len(proposer.requests) == 1
    assert trials.parents == [None]


def test_known_invalid_pi_api_is_rejected_before_ale_trial():
    port, proposer = adapter(), Proposer()
    trials = Trials(port)

    result = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=proposer,
        objective="improve",
        iterations=1,
        candidate_check=lambda parent, candidate: (
            "Pi 1.5.0 has no pi.appendSystemPrompt API. No ALE trial was run."
        ),
    ).optimize(
        SourceTree("a" * 40, {"candidate.ts": b"seed"}),
        budget=TrialBudget(2),
        run_trial=trials,
    )
    rejected = result.search_record["observations"][-1]
    assert rejected["status"] == "rejected"
    assert "no pi.appendSystemPrompt API" in rejected["rejection_reason"]
    assert "score" not in rejected
    assert trials.parents == [None]


def test_materializer_io_failure_is_not_candidate_validation(monkeypatch):
    port = adapter()

    def broken(*args):
        raise OSError("source storage unavailable")

    monkeypatch.setattr(port.materializer, "materialize", broken)
    with pytest.raises(OSError, match="source storage unavailable"):
        port.rebuild(SourceTree("a" * 40, {"candidate.ts": b"seed"}), {"candidate.ts": "new"})


@pytest.mark.parametrize("second_scores", [False, True])
def test_revision_search_uses_unscored_baseline_as_edit_origin(second_scores):
    port = adapter()

    class FromSeed(Proposer):
        def propose(self, request):
            self.requests.append(asdict(request))
            return CodeProposal(
                "baseline",
                {"candidate.ts": f"export const n={request.iteration};"},
                "Try another edit",
                {},
            )

    def feedback(trial):
        if not second_scores or trial.candidate_id != "iteration-000002":
            raise SearchNoSubmission("No eligible public round")
        return {}

    proposer = FromSeed()
    trials = Trials(port)
    seed = SourceTree("a" * 40, {"candidate.ts": b"export const n=0;"})
    proposal = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=proposer,
        objective="improve",
        iterations=2,
        feedback=feedback,
        allow_unscored_baseline=True,
    ).optimize(seed, budget=TrialBudget(3), run_trial=trials)
    assert trials.trials_used == 3
    assert proposer.requests[1]["frontier"]["best"] is None
    assert set(proposer.requests[1]["population"]) == {"baseline"}
    assert proposal.search_record["best"] == ("iteration-000002" if second_scores else None)
    assert "score" not in proposal.search_record["observations"][0]


def test_pending_candidate_effect_requires_explicit_reconciler(tmp_path):
    path = tmp_path / "effect.json"
    port = adapter()
    parent = SourceTree("a" * 40, {"candidate.ts": b"seed"})
    candidate = port.rebuild(parent, {"candidate.ts": "changed"})

    def failed(parent, candidate):
        raise RuntimeError("mock interrupted")

    def optimizer(journal, check, reconcile=None):
        return MetaHarnessOptimizer(
            artifact_adapter=port,
            proposer=Proposer(),
            objective="improve",
            journal=journal,
            candidate_check=check,
            reconcile_candidate_effect=reconcile,
        )

    with pytest.raises(RuntimeError, match="mock interrupted"):
        optimizer(SearchJournal(path, {}), failed)._check_candidate_effect(parent, candidate)
    with pytest.raises(RuntimeError, match="unresolved"):
        optimizer(SearchJournal(path, {}, resume=True), failed)._check_candidate_effect(
            parent, candidate
        )

    calls = []

    def recover(saved_parent, saved_candidate):
        calls.append((saved_parent, saved_candidate))
        return None

    optimizer(SearchJournal(path, {}, resume=True), failed, recover)._check_candidate_effect(
        parent, candidate
    )
    assert calls == [(parent, candidate)]
    replay = SearchJournal(path, {}, resume=True)
    optimizer(replay, failed, failed)._check_candidate_effect(parent, candidate)
    assert len(calls) == 1


def test_pending_candidate_effect_checks_source_identity_before_reconciliation(tmp_path):
    path = tmp_path / "effect.json"
    port = adapter()
    parent = SourceTree("a" * 40, {"candidate.ts": b"seed"})
    candidate = port.rebuild(parent, {"candidate.ts": "changed"})
    other = port.rebuild(parent, {"candidate.ts": "different"})

    def failed(*args):
        raise RuntimeError("mock interrupted")

    first = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=Proposer(),
        objective="improve",
        journal=SearchJournal(path, {}),
        candidate_check=failed,
    )
    with pytest.raises(RuntimeError, match="mock interrupted"):
        first._check_candidate_effect(parent, candidate)
    resumed = MetaHarnessOptimizer(
        artifact_adapter=port,
        proposer=Proposer(),
        objective="improve",
        journal=SearchJournal(path, {}, resume=True),
        candidate_check=failed,
        reconcile_candidate_effect=failed,
    )
    with pytest.raises(ValueError, match="recorded identity"):
        resumed._check_candidate_effect(parent, other)
