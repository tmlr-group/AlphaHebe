"""Constructed recovery receipts: no model/network or private cases."""

import json
import uuid

import pytest

from alphahebe.integrations.pi.recovery_migration import migrate_context_checkpoint
from alphahebe.runs.optimizer_checkpoint import OptimizerCheckpoint
from alphahebe.runs.search_journal import SearchJournal


def fixture(tmp_path):
    session = {"model": "example", "provider": "fixture", "bridge_sha256": "old"}
    identity = {"session": session, "objective": "unchanged"}
    source = tmp_path / "old" / "method.json"
    owner = OptimizerCheckpoint(source.with_suffix(".checkpoint.json"), identity)
    index = owner.begin_operation({"name": "evaluate", "arguments": {"candidate": "c0"}})
    owner.complete_operation(index, {"score": 0.5})
    owner.save_session_checkpoint(
        {
            "schema": "alphahebe.pi-session.v1",
            "session_id": str(uuid.uuid4()),
            "binding": {
                "identity": session,
                "tools": [],
                "skills": [],
                "prompt_sha256": "prompt",
                "system_prompt_sha256": "system",
            },
            "phase": "running",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Continue"}]}],
            "tool_receipts": [],
        }
    )
    journal = SearchJournal(source.with_suffix(".trials.json"), identity)
    journal.call({"candidate": "c0"}, lambda: {"score": 0.5})
    new = {**session, "auto_compaction": True, "bridge_sha256": "new"}
    return source, identity, new


def test_migration_preserves_receipts_and_does_not_execute(tmp_path):
    source, identity, session = fixture(tmp_path)
    old = source.with_suffix(".checkpoint.json").read_bytes()
    destination = tmp_path / "new" / "method.json"
    receipt = migrate_context_checkpoint(
        source,
        destination,
        expected_identity=identity,
        session_identity=session,
        compatibility_proof={"unchanged_execution_code": "synthetic proof"},
    )
    owner = OptimizerCheckpoint(
        destination.with_suffix(".checkpoint.json"), receipt["new_identity"], resume=True
    )
    assert owner.operations[0]["result"] == {"score": 0.5}
    context = owner.get_session_checkpoint()
    assert context["binding"]["identity"] == session
    assert context["controller_cursor"] == 1
    assert context["messages"] == json.loads(old)["state"]["session_checkpoint"]["messages"]
    journal = SearchJournal(
        destination.with_suffix(".trials.json"), receipt["new_identity"], resume=True
    )

    def forbidden():
        raise AssertionError("Completed trial must not execute")

    assert journal.call({"candidate": "c0"}, forbidden) == {"score": 0.5}
    assert source.with_suffix(".checkpoint.json").read_bytes() == old
    assert (
        json.loads(destination.with_suffix(".migration.json").read_text())["trials_retained"] == 1
    )


def test_model_change_and_missing_proof_are_refused(tmp_path):
    source, identity, session = fixture(tmp_path)
    destination = tmp_path / "new" / "method.json"
    with pytest.raises(ValueError, match="cannot change model"):
        migrate_context_checkpoint(
            source,
            destination,
            expected_identity=identity,
            session_identity={**session, "model": "other"},
            compatibility_proof={"proof": 1},
        )
    with pytest.raises(ValueError, match="evidence"):
        migrate_context_checkpoint(
            source,
            destination,
            expected_identity=identity,
            session_identity=session,
            compatibility_proof={},
        )
    assert not destination.parent.exists()
