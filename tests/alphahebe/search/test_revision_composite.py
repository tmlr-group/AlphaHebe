"""Measured synthetic inputs pin the configurable composite score definition."""

import pytest

from alphahebe.search import RevisionSearchConfig


def acceptance(fixed):
    return {
        "checks": [
            {"kind": "repair", "status": "passed" if i < fixed else "failed"} for i in range(4)
        ]
    }


def audit(gains=0, losses=0):
    return {
        "status": "measured",
        "example_ids": list(range(4)),
        "counts": {"unverified": 0},
        "cases": [
            {
                "incorrect_to_correct": i < gains,
                "correct_to_incorrect": gains <= i < gains + losses,
                "agreement_verified": True,
            }
            for i in range(4)
        ],
    }


def test_equal_weight_score_counts_fixes_and_both_extra_directions():
    c = RevisionSearchConfig("sequential-repair", 10)
    r = c.score(0.75, acceptance(3), audit(2, 1))
    assert r["score"] == pytest.approx((0.75 + 0.75 + 0.25) / 3)
    assert (r["extra_gained"], r["extra_lost"]) == (2, 1)
    assert c.score(0.75, acceptance(3), audit(2, 2))["score"] < r["score"]
    assert c.score(0.75, acceptance(4), audit(2, 1))["score"] > r["score"]


def test_configured_weights_and_quality_range_are_used():
    c = RevisionSearchConfig("sequential-repair", 1, (2.0, 1.0, 1.0), (0.0, 100.0))
    assert c.score(75, acceptance(2), audit(1, 0))["score"] == pytest.approx(
        (2 * 0.75 + 0.5 + 0.25) / 4
    )
    with pytest.raises(ValueError, match="quality_bounds"):
        c.score(101, acceptance(2), audit())


def test_success_does_not_end_chain_and_earlier_best_can_win():
    c = RevisionSearchConfig("sequential-repair", 2)
    assert c.decide(unresolved=False, attempt=0)["status"] == "repair_required"
    assert c.decide(unresolved=False, attempt=1)["status"] == "repair_required"
    assert c.decide(unresolved=True, attempt=2)["status"] == "released"
    parent = c.score(0.5, acceptance(0), audit(), reference=True)
    rows = {
        "c1": {"search_score": c.score(0.8, acceptance(3), audit(1, 1))},
        "c2": {"repair_of": "c1", "search_score": c.score(0.9, acceptance(4), audit(2, 0))},
        "c3": {"repair_of": "c2", "search_score": c.score(0.7, acceptance(2), audit(0, 1))},
    }
    assert c.select(rows, "c3", "seed", parent)["selected"] == "c2"
    with pytest.raises(ValueError, match="every configured revision"):
        c.select(rows, "c2", "seed", parent)
    tied = {k: {**v, "search_score": parent} for k, v in rows.items()}
    assert c.select(tied, "c3", "seed", parent)["selected"] == "seed"


def test_missing_feedback_cannot_turn_into_a_zero_score():
    c = RevisionSearchConfig("sequential-repair", 1)
    with pytest.raises(ValueError, match="repair checks"):
        c.score(0.5, None, audit())
    a = audit()
    a["counts"]["unverified"] = 1
    with pytest.raises(ValueError, match="complete extra-task"):
        c.score(0.5, acceptance(1), a)


@pytest.mark.parametrize(
    "weights", [(0.0, 0.0, 0.0), (-1.0, 1.0, 1.0), (float("nan"), 1.0, 1.0), (True, 1.0, 1.0)]
)
def test_invalid_weights_rejected_before_any_evaluation(weights):
    with pytest.raises(ValueError):
        RevisionSearchConfig("sequential-repair", 1, weights)
