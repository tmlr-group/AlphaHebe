"""Durable receipts for controller replay, constructed without external tool execution."""

from __future__ import annotations

import json

import pytest

from alphahebe._internal.json_file import digest, write_json
from alphahebe.runs.optimizer_checkpoint import OptimizerCheckpoint


def request(name="evaluate", **arguments):
    return {"name": name, "arguments": arguments}


def test_pending_survives_restart_and_reentry_does_not_execute_or_replace_it(tmp_path):
    path = tmp_path / "optimizer.json"
    store = OptimizerCheckpoint(path, {"run": "synthetic"})
    index = store.begin_operation(request(candidate="candidate-1"))
    receipt = store.operations[0]
    original_bytes = path.read_bytes()

    resumed = OptimizerCheckpoint(path, {"run": "synthetic"}, resume=True)
    assert resumed.operations == [receipt]
    assert resumed.begin_operation(request(candidate="candidate-1")) == index
    assert path.read_bytes() == original_bytes
    assert resumed.operations[0]["status"] == "pending"
    with pytest.raises(ValueError, match="pending operation request changed"):
        resumed.begin_operation(request(candidate="candidate-2"))
    with pytest.raises(RuntimeError, match="unresolved pending"):
        resumed.complete_segment({"status": "finished"})

    resumed.complete_operation(index, {"score": 1.0, "events": [{"kind": "evaluation"}]})
    assert OptimizerCheckpoint(path, {"run": "synthetic"}, resume=True).operations == [
        {
            **receipt,
            "status": "complete",
            "result": {"score": 1.0, "events": [{"kind": "evaluation"}]},
        }
    ]


def test_session_cursor_retains_missing_ack_window_and_final_phase(tmp_path):
    path = tmp_path / "optimizer.json"
    store = OptimizerCheckpoint(path, {})
    store.save_session_checkpoint({"phase": "tools", "messages": [{"tool": "evaluate"}]})
    first = store.begin_operation(request(candidate="first"))
    store.complete_operation(first, {"score": 0.5})

    resumed = OptimizerCheckpoint(path, {}, resume=True)
    assert resumed.get_session_checkpoint()["controller_cursor"] == 0
    assert resumed.operations[0]["status"] == "complete"
    resumed.save_session_checkpoint(resumed.get_session_checkpoint())
    resumed = OptimizerCheckpoint(path, {}, resume=True)
    assert resumed.get_session_checkpoint()["controller_cursor"] == 0
    assert resumed.operations[0]["status"] == "complete"
    resumed.save_session_checkpoint({"phase": "final", "response": "finished"})
    assert resumed.get_session_checkpoint() == {
        "phase": "final",
        "response": "finished",
        "controller_cursor": 1,
    }
    assert resumed.complete_segment({"winner": "first", "events": [{"kind": "finish"}]}) == 0
    assert resumed.segment_number == 1
    assert resumed.get_session_checkpoint() is None
    second = resumed.begin_operation(request(candidate="second"))
    assert second == 1
    assert resumed.operations[1]["segment"] == 1
    resumed.complete_operation(second, {"score": 0.7})
    resumed.save_session_checkpoint({"phase": "tools"})
    resumed.clear_session_checkpoint()
    reopened = OptimizerCheckpoint(path, {}, resume=True)
    assert reopened.get_session_checkpoint() is None
    assert reopened.completed_segments == [
        {
            "number": 0,
            "controller_cursor": 1,
            "result": {"winner": "first", "events": [{"kind": "finish"}]},
            "transition": None,
        }
    ]


def test_records_are_deep_copied_and_completion_receipt_is_idempotent(tmp_path):
    identity = {"version": {"name": "original"}}
    store = OptimizerCheckpoint(tmp_path / "optimizer.json", identity)
    identity["version"]["name"] = "caller-mutated"
    call = request(candidate={"name": "original"})
    index = store.begin_operation(call)
    call["arguments"]["candidate"]["name"] = "caller-mutated"
    result = {"score": [1.0]}
    store.complete_operation(index, result)
    result["score"].append(0.0)
    store.complete_operation(index, {"score": [1.0]})
    with pytest.raises(ValueError, match="result changed"):
        store.complete_operation(index, {"score": [0.0]})
    snapshot = {"context": {"messages": ["original"]}}
    store.save_session_checkpoint(snapshot)
    snapshot["context"]["messages"].append("caller-mutated")
    store.operations[0]["result"]["score"].append("getter-mutated")
    store.get_session_checkpoint()["context"]["messages"].append("getter-mutated")
    assert store.get_session_checkpoint()["context"] == {"messages": ["original"]}
    store.complete_segment({"winner": {"name": "original"}})
    store.completed_segments[0]["result"]["winner"]["name"] = "getter-mutated"

    reopened = OptimizerCheckpoint(store.path, {"version": {"name": "original"}}, resume=True)
    assert reopened.operations[0]["request"] == request(candidate={"name": "original"})
    assert reopened.operations[0]["result"] == {"score": [1.0]}
    assert reopened.completed_segments[0]["result"] == {"winner": {"name": "original"}}


def test_segment_start_and_next_action_survive_restart_and_are_copied(tmp_path):
    path = tmp_path / "optimizer.json"
    store = OptimizerCheckpoint(path, {})
    metadata = {"progress_before": [0, 1, "original"]}
    store.begin_segment(metadata)
    metadata["progress_before"][2] = "caller-mutated"
    reopened = OptimizerCheckpoint(path, {}, resume=True)
    assert reopened.get_segment_metadata() == {"progress_before": [0, 1, "original"]}
    original = path.read_bytes()
    reopened.begin_segment(reopened.get_segment_metadata())
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="active segment metadata changed"):
        reopened.begin_segment({"progress_before": [0, 1, "changed"]})
    transition = {"action": "continue"}
    reopened.complete_segment({"text": "done"}, transition=transition)
    transition["action"] = "caller-mutated"
    reopened = OptimizerCheckpoint(path, {}, resume=True)
    assert reopened.get_segment_metadata() is None
    assert reopened.completed_segments[-1]["transition"] == {"action": "continue"}
    reopened.completed_segments[-1]["transition"]["action"] = "getter-mutated"
    assert reopened.completed_segments[-1]["transition"] == {"action": "continue"}


def test_old_checkpoint_without_segment_decision_is_not_silently_resumed(tmp_path):
    path = tmp_path / "optimizer.json"
    OptimizerCheckpoint(path, {})
    saved = json.loads(path.read_text())
    state = saved["state"]
    state["version"] = 1
    del state["segment_metadata"]
    write_json(path, {"state": state, "digest": digest(state)})
    with pytest.raises(ValueError, match="version 1 has no segment transitions"):
        OptimizerCheckpoint(path, {}, resume=True)


def test_identity_and_json_types_are_exact_and_resume_is_explicit(tmp_path):
    path = tmp_path / "optimizer.json"
    store = OptimizerCheckpoint(path, {"flag": 1})
    with pytest.raises(FileExistsError, match="explicit resume"):
        OptimizerCheckpoint(path, {"flag": 1})
    with pytest.raises(FileNotFoundError, match="missing"):
        OptimizerCheckpoint(tmp_path / "missing.json", {}, resume=True)
    with pytest.raises(ValueError, match="identity changed"):
        OptimizerCheckpoint(path, {"flag": True}, resume=True)
    index = store.begin_operation(request(flag=1))
    with pytest.raises(ValueError, match="request changed"):
        store.begin_operation(request(flag=True))
    store.complete_operation(index, 1)
    with pytest.raises(ValueError, match="result changed"):
        store.complete_operation(index, True)


@pytest.mark.parametrize(
    "invalid", [{}, {"name": "", "arguments": {}}, {"name": "x", "arguments": []}]
)
def test_bad_request_and_non_json_result_leave_receipts_unchanged(tmp_path, invalid):
    store = OptimizerCheckpoint(tmp_path / "optimizer.json", {})
    with pytest.raises(ValueError, match="name and arguments"):
        store.begin_operation(invalid)
    assert store.operations == []
    index = store.begin_operation(request())
    with pytest.raises(ValueError):
        store.complete_operation(index, {"score": float("nan")})
    with pytest.raises(ValueError, match="index"):
        store.complete_operation(True, {})
    assert store.operations[0]["status"] == "pending"


@pytest.mark.parametrize("cursor", [-1, 1, True])
def test_model_snapshot_cannot_claim_uncommitted_receipts(tmp_path, cursor):
    store = OptimizerCheckpoint(tmp_path / "optimizer.json", {})
    with pytest.raises(ValueError, match="controller_cursor"):
        store.save_session_checkpoint({"controller_cursor": cursor})
    assert store.get_session_checkpoint() is None


@pytest.mark.parametrize(
    "corruption",
    [
        "version",
        "extra_state",
        "operation_index",
        "operation_id",
        "operation_segment",
        "operation_request",
        "pending_result",
        "multiple_pending",
        "segment_number",
        "segment_cursor",
        "session_cursor",
        "old_segment_session",
    ],
)
def test_rehashed_malformed_records_fail_closed(tmp_path, corruption):
    path = tmp_path / "optimizer.json"
    store = OptimizerCheckpoint(path, {})
    first = store.begin_operation(request(candidate="first"))
    store.complete_operation(first, {"score": 1})
    store.complete_segment({"winner": "first"})
    store.save_session_checkpoint({"phase": "tools"})
    store.begin_operation(request(candidate="second"))
    saved = json.loads(path.read_text())
    state = saved["state"]
    if corruption == "version":
        state["version"] = True
    elif corruption == "extra_state":
        state["unknown"] = "ignored"
    elif corruption == "operation_index":
        state["operations"][1]["index"] = 3
    elif corruption == "operation_id":
        state["operations"][1]["operation_id"] = "corrupted"
    elif corruption == "operation_segment":
        operation = state["operations"][1]
        operation["segment"] = 0
        operation["operation_id"] = digest(
            {"identity": {}, "index": 1, "segment": 0, "request": operation["request"]}
        )
    elif corruption == "operation_request":
        state["operations"][1]["request"]["arguments"] = []
    elif corruption == "pending_result":
        state["operations"][1]["result"] = {"pretend": "complete"}
    elif corruption == "multiple_pending":
        state["operations"][0]["status"] = "pending"
        del state["operations"][0]["result"]
    elif corruption == "segment_number":
        state["segments"][0]["number"] = 4
    elif corruption == "segment_cursor":
        state["segments"][0]["controller_cursor"] = 2
    elif corruption == "session_cursor":
        state["session_checkpoint"]["controller_cursor"] = 2
    else:
        state["session_checkpoint"]["controller_cursor"] = 0
    write_json(path, {"state": state, "digest": digest(state)})
    with pytest.raises(ValueError):
        OptimizerCheckpoint(path, {}, resume=True)


@pytest.mark.parametrize(
    "content",
    [
        '{"state": {}, "digest": "x"}',
        '{"state": {}, "state": {}, "digest": "x"}',
        '{"state": {"value": NaN}, "digest": "x"}',
        "{incomplete",
    ],
)
def test_malformed_envelope_cannot_be_loaded(tmp_path, content):
    path = tmp_path / "optimizer.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        OptimizerCheckpoint(path, {}, resume=True)


def test_checksum_corruption_cannot_be_loaded(tmp_path):
    path = tmp_path / "optimizer.json"
    OptimizerCheckpoint(path, {})
    saved = json.loads(path.read_text())
    saved["digest"] = "corrupted"
    write_json(path, saved)
    with pytest.raises(ValueError, match="digest mismatch"):
        OptimizerCheckpoint(path, {}, resume=True)


@pytest.mark.parametrize("transition", ["begin", "complete", "session", "segment", "metadata"])
def test_atomic_replace_failure_preserves_prior_receipt_and_requires_reopen(
    tmp_path, monkeypatch, transition
):
    from alphahebe._internal import json_file

    path = tmp_path / "optimizer.json"
    store = OptimizerCheckpoint(path, {})
    if transition != "begin":
        index = store.begin_operation(request())
    if transition == "segment":
        store.complete_operation(index, {"score": 1})
    original_bytes = path.read_bytes()

    def interrupted_replace(source, target):
        raise OSError("synthetic crash before replace")

    with monkeypatch.context() as patch:
        patch.setattr(json_file.os, "replace", interrupted_replace)
        with pytest.raises(OSError, match="before replace"):
            if transition == "begin":
                store.begin_operation(request())
            elif transition == "complete":
                store.complete_operation(index, {"score": 1})
            elif transition == "session":
                store.save_session_checkpoint({"phase": "tools"})
            elif transition == "segment":
                store.complete_segment({"winner": "first"}, transition={"action": "continue"})
            else:
                store.begin_segment({"progress_before": [0]})
    assert path.read_bytes() == original_bytes
    assert not list(tmp_path.glob(".state-*"))
    with pytest.raises(RuntimeError, match="reopen"):
        store.get_session_checkpoint()
    reopened = OptimizerCheckpoint(path, {}, resume=True)
    assert reopened.segment_number == 0
    if transition == "begin":
        assert reopened.operations == []
    else:
        assert reopened.operations[0]["status"] == (
            "complete" if transition == "segment" else "pending"
        )


def test_fsync_failure_after_replace_requires_reload_of_possible_completed_receipt(
    tmp_path, monkeypatch
):
    from alphahebe._internal import json_file

    path = tmp_path / "optimizer.json"
    store = OptimizerCheckpoint(path, {})
    index = store.begin_operation(request())
    original_fsync = json_file.os.fsync
    calls = 0

    def interrupted_directory_fsync(descriptor):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic directory fsync failure")
        original_fsync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(json_file.os, "fsync", interrupted_directory_fsync)
        with pytest.raises(OSError, match="directory fsync"):
            store.complete_operation(index, {"score": 1})
    with pytest.raises(RuntimeError, match="reopen"):
        store.begin_operation(request(candidate="next"))
    reopened = OptimizerCheckpoint(path, {}, resume=True)
    assert reopened.operations[0]["status"] == "complete"
    assert reopened.operations[0]["result"] == {"score": 1}
