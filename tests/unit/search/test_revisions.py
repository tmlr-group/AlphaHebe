"""Pure strategy boundaries; optimizer tests exercise actual measured chains."""

import pytest

from alphahebe.optimization.lifecycle.revisions import RevisionSearchConfig, resolve_revision_search


def test_sequential_search_stops_after_ten_revisions_not_ten_candidates():
    config = RevisionSearchConfig("repair-until-pass", 10)
    for attempt in range(10):
        assert config.decide(unresolved=True, attempt=attempt)["status"] == "repair_required"
    assert config.decide(unresolved=True, attempt=10)["status"] == "rejected"
    assert config.decide(unresolved=False, attempt=10)["status"] == "released"


def test_zero_revision_sequential_search_rejects_unfixed_initial_draft():
    config = RevisionSearchConfig("repair-until-pass", 0)
    assert config.decide(unresolved=True, attempt=0)["status"] == "rejected"


def test_feedback_only_is_not_reported_as_repaired():
    config = RevisionSearchConfig()
    decision = config.decide(unresolved=True, attempt=0)
    assert decision["status"] == "released"
    assert decision["unresolved"] is True
    with pytest.raises(ValueError, match="outstanding"):
        config.next_revision("c1", {"hebe_acceptance": {"status": "repair_required"}})


def test_revision_inherits_failed_version_without_changing_comparison_parent():
    config = RevisionSearchConfig("sequential-repair", 2)
    row = {"parent": "seed", "repair_attempt": 1, "hebe_acceptance": {"status": "repair_required"}}
    assert config.next_revision("c2", row) == {"repair_of": "c2", "repair_attempt": 2}
    assert row["parent"] == "seed"
    for status in ["proposed", "superseded", "rejected", "released"]:
        with pytest.raises(ValueError, match="outstanding"):
            config.next_revision("c2", {**row, "hebe_acceptance": {"status": status}})
    with pytest.raises(ValueError, match="outstanding"):
        config.next_revision("c3", {**row, "repair_attempt": 2})


@pytest.mark.parametrize(
    "strategy,budget",
    [
        ("unknown", 1),
        ("sequential-repair", -1),
        ("sequential-repair", True),
        ("sequential-repair", 1.0),
        ("feedback-only", 1),
    ],
)
def test_invalid_configuration_rejected_before_execution(strategy, budget):
    with pytest.raises(ValueError):
        RevisionSearchConfig(strategy, budget)


def test_legacy_entrypoint_resolves_to_one_strategy_and_rejects_conflicts():
    assert resolve_revision_search(None, None) == RevisionSearchConfig()
    assert resolve_revision_search(None, 0) == RevisionSearchConfig()
    explicit = RevisionSearchConfig("repair-until-pass", 10)
    assert resolve_revision_search(None, 10) == explicit
    assert resolve_revision_search(explicit, None) is explicit
    with pytest.raises(ValueError, match="not both"):
        resolve_revision_search(explicit, 0)
    with pytest.raises(ValueError, match="RevisionSearchConfig"):
        resolve_revision_search({"strategy": "sequential-repair"}, None)
    assert explicit.identity != RevisionSearchConfig("repair-until-pass", 9).identity
