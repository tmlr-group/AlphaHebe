"""Source-step admission is atomic and never exposes unmeasured parents."""

from types import SimpleNamespace

import pytest

from alphahebe.optimization.methods.text.meta_harness.archive import SourceArchive
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal


def archive():
    return SourceArchive(
        SimpleNamespace(
            candidate_digest=lambda candidate: candidate,
            files=lambda candidate: {"source.ts": candidate},
            rebuild=lambda candidate, files: files["source.ts"],
        )
    )


def receipt(digest="a", score=1.0):
    return SimpleNamespace(artifact_digest=digest, candidate_id="trial", score=score)


def test_empty_archive_cannot_propose_and_failed_receipt_cannot_become_parent():
    state = archive()
    with pytest.raises(ValueError, match="measured baseline"):
        state.request(1, "improve")
    with pytest.raises(ValueError, match="identity mismatch"):
        state.observe("baseline", "a", None, receipt("wrong"), {})
    assert state.candidates == {} and state.best is None
    with pytest.raises(ValueError, match="unknown parent"):
        state.rebuild(CodeProposal("baseline", {"source.ts": "b"}, "repair", {}))


@pytest.mark.parametrize("score", [True, float("nan"), float("inf")])
def test_invalid_aggregate_score_cannot_partially_admit_candidate(score):
    state = archive()
    with pytest.raises(ValueError, match="finite score"):
        state.observe("baseline", "a", None, receipt(score=score), {"per_task": {"p": 1}})
    assert state.candidates == state.frontier == {}
    assert state.observations == []


def test_invalid_late_task_leaves_frontier_unchanged():
    state = archive()
    with pytest.raises(ValueError, match="finite scores"):
        state.observe("baseline", "a", None, receipt(), {"per_task": {"first": 1, "bad": True}})
    assert state.frontier == {}
    assert state.candidates == {}


def test_request_and_feedback_cannot_mutate_authoritative_history():
    state = archive()
    feedback = {"per_task": {"p": 1}, "evidence": {"trace": "authorized"}}
    state.observe("baseline", "a", None, receipt(), feedback)
    feedback["evidence"]["trace"] = "mutated"
    request = state.request(1, "repair")
    request.observations[0]["feedback"]["evidence"]["trace"] = "also mutated"
    assert (
        state.request(2, "repair").observations[0]["feedback"]["evidence"]["trace"] == "authorized"
    )
    assert state.rebuild(CodeProposal("baseline", {"source.ts": "b"}, "repair", {})) == "b"
    with pytest.raises(ValueError, match="already measured"):
        state.observe("baseline", "a", None, receipt(), {})


def test_execution_receipt_is_unique_but_distinct_from_source_label():
    state = archive()
    state.observe("baseline", "a", None, receipt(), {})
    assert state.observations[0]["trial_id"] == "trial"
    with pytest.raises(ValueError, match="unique nonempty execution"):
        state.observe("candidate", "a", "baseline", receipt(), {})
    assert set(state.candidates) == {"baseline"}
    with pytest.raises(ValueError, match="name must be nonempty"):
        archive().observe("", "a", None, receipt(), {})
