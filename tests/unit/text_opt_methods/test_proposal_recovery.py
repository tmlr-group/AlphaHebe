"""Rejected proposals advance the search and replay as completed failed attempts."""

import pytest

from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
)
from alphahebe.runs.search_journal import SearchJournal
from tests.unit.text_opt_methods.test_meta_harness import Trials, adapter


@pytest.mark.parametrize(
    "kind", ["invalid_json", "invalid_schema", "syntax", "truncated", "no_submission", "call_limit"]
)
def test_failed_proposal_then_valid_next_round_and_exact_replay(tmp_path, kind):
    port = adapter()
    requests = []

    class Proposer:
        identity = {"fixture": "failure-then-success"}

        def propose(self, request):
            requests.append(request)
            if request.iteration == 1:
                raise ProposalRejected(kind)
            assert request.observations[-1]["status"] == "proposal_failed"
            assert request.observations[-1]["feedback"]["kind"] == kind
            assert set(request.population) == {"baseline"}
            return CodeProposal(
                "baseline", {"candidate.ts": "export default 2;"}, "General change", {}
            )

    path = tmp_path / "journal.json"
    baseline = SourceTree("a" * 40, {"candidate.ts": b"export default 1;"})

    def run(resume=False):
        trial = Trials(port)
        result = MetaHarnessOptimizer(
            artifact_adapter=port,
            proposer=Proposer(),
            objective="General change",
            iterations=2,
            journal=SearchJournal(path, {"test": kind}, resume=resume),
        ).optimize(baseline, budget=TrialBudget(3), run_trial=trial)
        assert trial.trials_used == 2
        return result

    first = run()
    assert first.search_record["best"] == "iteration-000002"
    assert len(requests) == 2
    assert run(resume=True) == first
    assert len(requests) == 2


def test_configuration_or_integrity_error_remains_fatal():
    port = adapter()

    class Broken:
        identity = {}

        def propose(self, request):
            raise ValueError("model identity mismatch")

    with pytest.raises(ValueError, match="model identity mismatch"):
        MetaHarnessOptimizer(
            artifact_adapter=port, proposer=Broken(), objective="General change", iterations=2
        ).optimize(
            SourceTree("a" * 40, {"candidate.ts": b"export default 1;"}),
            budget=TrialBudget(3),
            run_trial=Trials(port),
        )


def test_all_rejected_proposals_keep_only_measured_baseline():
    port = adapter()

    class Reject:
        identity = {}

        def propose(self, request):
            raise ProposalRejected("truncated")

    trial = Trials(port)
    result = MetaHarnessOptimizer(
        artifact_adapter=port, proposer=Reject(), objective="General change", iterations=2
    ).optimize(
        SourceTree("a" * 40, {"candidate.ts": b"export default 1;"}),
        budget=TrialBudget(3),
        run_trial=trial,
    )
    assert trial.trials_used == 1
    assert result.search_record["best"] == "baseline"
    assert [row["status"] for row in result.search_record["observations"]] == [
        "evaluated",
        "proposal_failed",
        "proposal_failed",
    ]
