"""Explicit task semantics do not require classification or output-repair fields."""

import pytest

from alphahebe.optimization.evidence.repair import compare_training_outputs
from alphahebe.optimization.lifecycle.revisions import RevisionSearchConfig
from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig, resolve_scoring


def numeric_audit(before, after):
    def evidence(values):
        return {
            "batch": {"split": "train", "example_ids": [str(i) for i in range(len(values))]},
            "scores": values,
            "examples": [{"task_id": str(i), "public_input": {"x": i}} for i in range(len(values))],
        }

    return {
        "status": "measured",
        "example_ids": [str(i) for i in range(len(before))],
        "counts": {"unverified": 0},
        "cases": compare_training_outputs(evidence(before), evidence(after)),
    }


def test_unbounded_quality_only_accepts_arbitrary_continuous_values():
    result = ScoringConfig().score(426.25)
    assert result["score"] == 426.25
    assert result["repair_fraction"] is None
    assert result["extra_count"] is None
    assert ScoringConfig(quality_direction="minimize").score(426.25)["score"] == -426.25


@pytest.mark.parametrize("mode,expected", [("quality", 0.8), ("quality-improvement", 0.4)])
@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_extra_numeric_quality_needs_no_binary_agreement(mode, expected, direction):
    before, after = ([40, 40], [80, 80]) if direction == "maximize" else ([60, 60], [20, 20])
    config = ScoringConfig(
        quality_direction=direction,
        quality_bounds=(0, 10),
        extra_weight=1,
        extra_mode=mode,
        extra_quality_bounds=(0, 100),
    )
    evidence = numeric_audit(before, after)
    quality = 8 if direction == "maximize" else 2
    result = config.score(quality, audit=evidence)
    assert result["extra_component"] == pytest.approx(expected)
    assert result["score"] == pytest.approx((0.8 + expected) / 2)
    assert result["extra_accuracy"] is None
    assert result["extra_before_quality"] == before[0]
    assert result["extra_after_quality"] == after[0]
    reference = config.score(quality, audit=evidence, reference=True)
    assert reference["extra_component"] == pytest.approx(0.4 if mode == "quality" else 0)


def test_enabled_checks_and_audits_fail_on_absence_or_unverified_measurement():
    repairs = ScoringConfig(quality_bounds=(0, 1), repair_weight=1)
    with pytest.raises(ValueError, match="declared repair checks"):
        repairs.score(0.5)
    with pytest.raises(ValueError, match="complete measured"):
        repairs.score(0.5, {"checks": [{"kind": "repair", "status": "unverified"}]})
    numeric = ScoringConfig(quality_weight=0, extra_weight=1, extra_mode="quality")
    with pytest.raises(ValueError, match="complete extra-task"):
        numeric.score(0.5)
    bad = numeric_audit([10], [20])
    bad["cases"][0]["status"] = "unverified"
    with pytest.raises(ValueError, match="comparable measured"):
        numeric.score(0.5, audit=bad)
    binary = ScoringConfig(quality_bounds=(0, 1), extra_weight=1, extra_mode="accuracy")
    with pytest.raises(ValueError, match="binary agreement"):
        binary.score(0.5, audit=numeric_audit([0], [1]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quality_direction": "unknown"},
        {"quality_weight": True},
        {"quality_weight": 0},
        {"quality_bounds": (1, 0)},
        {"repair_weight": 1},
        {"extra_weight": 1},
        {"extra_mode": "quality", "extra_weight": 1, "quality_bounds": (0, 1)},
        {"extra_quality_bounds": (0, 1)},
    ],
)
def test_unsupported_score_configuration_is_rejected_before_execution(kwargs):
    with pytest.raises(ValueError):
        ScoringConfig(**kwargs)


def test_explicit_scoring_has_one_authority_and_binds_direction_into_identity():
    revision = RevisionSearchConfig("sequential-repair", 1)
    scoring = ScoringConfig(quality_direction="minimize")
    assert resolve_scoring(revision, scoring) is scoring
    assert resolve_scoring(revision, None) == revision.scoring
    assert scoring.identity != ScoringConfig().identity
    with pytest.raises(ValueError, match="not both"):
        resolve_scoring(
            RevisionSearchConfig("sequential-repair", 1, quality_bounds=(0, 100)), scoring
        )
