"""Checks at the Diana record / Hebe search boundary for the five-round experiment."""

import copy

import pytest

from alphahebe.integrations.diana.benchmarks.ale_rounds import revision_record


def trial(direction, scores):
    entries = []
    best = None
    for number, raw in enumerate(scores, 1):
        entry = {"round": number, "finish_reason": "stop"}
        if raw is None:
            entry["outcome"] = "no_submission"
        else:
            sha = f"{number:064x}"
            entry.update(
                source_sha256=sha,
                public={
                    "evaluation_mode": "public",
                    "source_sha256": sha,
                    "public_seed_count": 50,
                    "case_results": [{"verdict": "ACCEPTED"}] * 50,
                    "score_type": direction,
                    "allow_score_non_ac": False,
                    "judge_result": "ACCEPTED",
                    "absolute_score": raw,
                },
            )
            reward = raw if direction == "maximize" else -raw
            if best is None or reward > best[0]:
                best = reward, number, sha
        entries.append(entry)
    report = {"outcome": "no_submission", "rounds": entries}
    private = {}
    if best:
        report.update(selected_round=best[1], outcome="selected")
        private = {"evaluation_mode": "private", "source_sha256": best[2], "absolute_score": 999}
    return {
        "task_id": "ale_bench_example",
        "task_metadata": {"score_type": direction},
        "metadata": {"ale_feedback": report},
        "score_metadata": private,
        "sample_index": 0,
    }


@pytest.mark.parametrize(
    ("direction", "selected", "reward"), [("maximize", 2, 8), ("minimize", 1, -3)]
)
def test_public_selection_and_private_isolation(direction, selected, reward):
    row = trial(direction, [3, 8, None, 8, 3])
    projected = revision_record(row, 5)
    assert (projected["selected_round"], projected["score"]) == (selected, reward)
    assert projected["rounds"][2]["outcome"] == "no_submission"
    private_failure = copy.deepcopy(row)
    private_failure.update(error={"stage": "score"}, score_metadata={})
    row["score_metadata"]["absolute_score"] = -12345
    assert revision_record(row, 5) == revision_record(private_failure, 5) == projected
    row["score_metadata"]["source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source differs"):
        revision_record(row, 5)


def test_missing_submissions_and_incomplete_public_judging():
    row = trial("maximize", [None] * 5)
    assert revision_record(row, 5)["score"] is None
    row["metadata"]["ale_feedback"]["rounds"].pop()
    with pytest.raises(RuntimeError, match="did not complete"):
        revision_record(row, 5)
