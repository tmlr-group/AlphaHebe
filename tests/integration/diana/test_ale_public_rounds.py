from copy import deepcopy

import pytest

from alphahebe.integrations.diana.benchmarks.ale_rounds import public_rounds


def test_earliest_public_best_and_private_independence():
    rounds = []
    for number, raw in enumerate([7, 11, 11, 1, 6], 1):
        digest = str(number) * 64
        rounds.append(
            {
                "round": number,
                "finish_reason": "stop",
                "source_sha256": digest,
                "public": {
                    "evaluation_mode": "public",
                    "public_seed_count": 50,
                    "score_type": "maximize",
                    "absolute_score": raw,
                    "source_sha256": digest,
                    "judge_result": "ACCEPTED",
                    "case_results": [{"verdict": "ACCEPTED"}] * 50,
                },
            }
        )
    row = {
        "metadata": {
            "ale_feedback": {"rounds": rounds, "outcome": "selected", "selected_round": 2}
        },
        "score_metadata": {"absolute_score": 1},
        "score": 10,
    }
    before = public_rounds(row, rounds=5)
    changed = deepcopy(row)
    changed.update(score=1000, score_metadata={"judge_result": "INTERNAL_ERROR"})
    assert public_rounds(changed, rounds=5) == before
    assert (before["selected_round"], before["search_reward"]) == (2, 11)
    row["metadata"]["ale_feedback"]["selected_round"] = 3
    with pytest.raises(ValueError, match="selection"):
        public_rounds(row, rounds=5)
