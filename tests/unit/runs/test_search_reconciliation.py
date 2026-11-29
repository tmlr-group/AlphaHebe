"""Pending calls recover only from explicit identity-bound owner records."""

import json

import pytest

from alphahebe._internal.json_file import digest, write_json
from alphahebe.runs.errors import RunPersistenceError
from alphahebe.runs.search_journal import SearchJournal


def _pending(path, request):
    journal = SearchJournal(path, {"run": "fixture"})

    def interrupted():
        raise ConnectionError("lost the caller after dispatch")

    with pytest.raises(ConnectionError):
        journal.call(request, interrupted)
    return SearchJournal(path, {"run": "fixture"}, resume=True)


def test_pending_reconciliation_reuses_durable_result_without_repeating_dispatch(tmp_path):
    path = tmp_path / "calls.json"
    receipt = tmp_path / "owner-receipt.json"
    request = {"kind": "controller", "iteration": 1}
    calls = []
    journal = SearchJournal(path, {"run": "fixture"})

    def execute():
        calls.append("dispatch")
        write_json(receipt, {"request": request, "result": {"candidate": "measured"}})
        raise ConnectionError("owner saved the result before the caller disconnected")

    with pytest.raises(ConnectionError):
        journal.call(request, execute)

    def reconcile(recorded_request):
        calls.append("recover")
        assert recorded_request == request
        return json.loads(receipt.read_text())

    resumed = SearchJournal(path, {"run": "fixture"}, resume=True)
    result = resumed.call(
        request, lambda: pytest.fail("must not dispatch again"), reconcile=reconcile
    )
    assert result == {"candidate": "measured"}
    result["candidate"] = "changed outside the journal"
    resumed.finish()
    saved = path.read_bytes()
    replay = SearchJournal(path, {"run": "fixture"}, resume=True)
    assert replay.call(
        request,
        lambda: pytest.fail("must not dispatch completed call"),
        reconcile=lambda _: pytest.fail("must not reconcile completed call"),
    ) == {"candidate": "measured"}
    assert calls == ["dispatch", "recover"]
    assert path.read_bytes() == saved


def test_failed_call_write_requires_reopening_and_reconciling(tmp_path, monkeypatch):
    path = tmp_path / "calls.json"
    identity = {"run": "fixture"}
    request = {"call": 1}
    journal = SearchJournal(path, identity)
    dispatches = []

    def fail_write(*_args):
        raise OSError("disk full")

    def execute():
        dispatches.append(request)
        monkeypatch.setattr("alphahebe.runs.search_journal.write_json", fail_write)
        return {"score": 1}

    with pytest.raises(RunPersistenceError, match="disk full"):
        journal.call(request, execute)
    assert journal.state["calls"][0]["status"] == "pending"
    assert json.loads(path.read_text())["state"]["calls"][0]["status"] == "pending"
    with pytest.raises(RunPersistenceError, match="reopen"):
        journal.call(request, lambda: pytest.fail("must not repeat the dispatch"))

    monkeypatch.setattr("alphahebe.runs.search_journal.write_json", write_json)
    resumed = SearchJournal(path, identity, resume=True)
    assert resumed.call(
        request,
        lambda: pytest.fail("must not repeat the dispatch"),
        reconcile=lambda recorded: {"request": recorded, "result": {"score": 1}},
    ) == {"score": 1}
    assert dispatches == [request]


@pytest.mark.parametrize("replaced", [False, True])
def test_failed_terminal_write_does_not_expose_unconfirmed_result(tmp_path, monkeypatch, replaced):
    path = tmp_path / "calls.json"
    journal = SearchJournal(path, {})
    result = {"selected": "candidate"}

    def fail_write(*args):
        if replaced:
            write_json(*args)
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr("alphahebe.runs.search_journal.write_json", fail_write)
        with pytest.raises(RunPersistenceError, match="disk full"):
            journal.complete(result)

    assert "terminal" not in journal.state
    with pytest.raises(RunPersistenceError, match="reopen"):
        journal.replay_result()
    assert SearchJournal(path, {}, resume=True).replay_result() == (result if replaced else None)


@pytest.mark.parametrize("use_reconciler", [False, True])
def test_pending_without_saved_result_stays_unresolved(tmp_path, use_reconciler):
    journal = _pending(tmp_path / "calls.json", {"call": 1})
    saved = journal.path.read_bytes()
    kwargs = {"reconcile": lambda _: None} if use_reconciler else {}
    with pytest.raises(RuntimeError, match="unresolved; refusing"):
        journal.call({"call": 1}, lambda: pytest.fail("must not repeat dispatch"), **kwargs)
    assert journal.cursor == 0
    assert journal.path.read_bytes() == saved


@pytest.mark.parametrize(
    "recovered",
    [
        [],
        {},
        {"request": {"call": 1}, "result": 1, "extra": True},
        {"request": {"call": 2}, "result": 1},
        {"request": {"call": True}, "result": 1},
        {"request": {"call": 1}, "result": float("nan")},
        {"request": {"call": 1}, "result": object()},
    ],
)
def test_invalid_reconciliation_cannot_complete_a_pending_call(tmp_path, recovered):
    journal = _pending(tmp_path / "calls.json", {"call": 1})
    saved = journal.path.read_bytes()
    with pytest.raises((TypeError, ValueError)):
        journal.call(
            {"call": 1},
            lambda: pytest.fail("must not dispatch"),
            reconcile=lambda _: recovered,
        )
    assert journal.cursor == 0
    assert journal.state["calls"][0]["status"] == "pending"
    assert journal.path.read_bytes() == saved


@pytest.mark.parametrize("changed", [2, True])
def test_changed_replay_request_is_rejected_before_reconciliation(tmp_path, changed):
    journal = _pending(tmp_path / "calls.json", {"call": 1})
    with pytest.raises(ValueError, match="recorded identity"):
        journal.call(
            {"call": changed},
            lambda: pytest.fail("must not dispatch"),
            reconcile=lambda _: pytest.fail("must not query a different owner request"),
        )


def test_reconciler_does_not_receive_a_reference_to_recorded_request(tmp_path):
    request = {"nested": {"call": 1}}
    journal = _pending(tmp_path / "calls.json", request)
    saved = journal.path.read_bytes()

    def reconcile(recorded_request):
        recorded_request["nested"]["call"] = 2
        return {"request": request, "result": None}

    assert (
        journal.call(request, lambda: pytest.fail("must not dispatch"), reconcile=reconcile) is None
    )
    assert journal.state["calls"][0]["request"] == request
    assert journal.path.read_bytes() != saved


def test_reconciler_exception_preserves_pending_record(tmp_path):
    journal = _pending(tmp_path / "calls.json", {"call": 1})
    saved = journal.path.read_bytes()

    def reconcile(_):
        raise LookupError("owner receipt is unavailable")

    with pytest.raises(LookupError):
        journal.call({"call": 1}, lambda: pytest.fail("must not dispatch"), reconcile=reconcile)
    assert journal.cursor == 0
    assert journal.path.read_bytes() == saved


def test_reconciler_is_used_only_for_pending_calls(tmp_path):
    path = tmp_path / "calls.json"
    journal = _pending(path, {"call": 1})
    journal.state["calls"][0]["status"] = "failed"
    write_json(path, {"state": journal.state, "digest": digest(journal.state)})
    resumed = SearchJournal(path, {"run": "fixture"}, resume=True)
    with pytest.raises(RuntimeError, match="unresolved; refusing"):
        resumed.call(
            {"call": 1},
            lambda: pytest.fail("must not dispatch"),
            reconcile=lambda _: pytest.fail("must not reconcile an unsupported state"),
        )


def test_invalid_reconciler_is_rejected_before_new_dispatch(tmp_path):
    journal = SearchJournal(tmp_path / "calls.json", {})
    saved = journal.path.read_bytes()
    with pytest.raises(TypeError, match="reconciler must be callable"):
        journal.call({}, lambda: pytest.fail("must not dispatch"), reconcile=True)
    assert journal.state["calls"] == []
    assert journal.path.read_bytes() == saved
