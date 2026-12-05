"""Later failed blocks retain the exact scientific identity of their repair epoch."""

import copy

import pytest

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.optimization.math_continuation import (
    _matches_recorded_search_epoch,
)


def identities():
    old = {
        "seed": 0,
        "search": {"evaluation_digest": "task", "implementation": {"code_digest": "a" * 64}},
    }
    new = copy.deepcopy(old)
    new["search"]["implementation"]["code_digest"] = "b" * 64
    return old, new


@pytest.mark.parametrize("record_type", ["legacy", "transition"])
def test_later_failed_block_accepts_only_a_recorded_code_epoch(tmp_path, record_type):
    old, new = identities()
    envelope = {**new["search"], "authority": "search", "candidate_id": "later-block"}
    assert not _matches_recorded_search_epoch(tmp_path, envelope, old, "later-block")
    transition = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    binding = {"transition": transition} if record_type == "legacy" else transition
    path = tmp_path / (
        "math-recovery-v1.json" if record_type == "legacy" else "code-transition-v1.json"
    )
    write_json(path, {"old_identity": old, "new_identity": new, "binding": binding})
    assert _matches_recorded_search_epoch(tmp_path, envelope, old, "later-block")
    assert not _matches_recorded_search_epoch(tmp_path, envelope, old, "different-block")
    changed = copy.deepcopy(envelope)
    changed["evaluation_digest"] = "different-task"
    assert not _matches_recorded_search_epoch(tmp_path, changed, old, "later-block")


def test_forged_scientific_transition_is_not_an_authorized_repair(tmp_path):
    old, new = identities()
    new["seed"] = 1
    transition = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    write_json(
        tmp_path / "code-transition-v1.json",
        {
            "old_identity": old,
            "new_identity": new,
            "binding": transition,
        },
    )
    envelope = {**new["search"], "authority": "search", "candidate_id": "later"}
    with pytest.raises(ValueError, match="non-code"):
        _matches_recorded_search_epoch(tmp_path, envelope, old, "later")
