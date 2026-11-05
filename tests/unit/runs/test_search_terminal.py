"""Terminal method journals seal outcomes without hiding unfinished calls."""

import pytest

from alphahebe._internal.json_file import digest, write_json
from alphahebe.runs.search_journal import SearchJournal


@pytest.mark.parametrize("call_count", [0, 1])
def test_terminal_result_round_trip_seals_calls_and_cannot_be_overwritten(tmp_path, call_count):
    path = tmp_path / "journal.json"
    journal = SearchJournal(path, {"run": "fixture"})
    for index in range(call_count):
        journal.call({"prompt": index}, lambda: {"text": "answer"})
    journal.complete({"selected": "baseline"})
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="already recorded"):
        journal.complete({"selected": "changed"})
    resumed = SearchJournal(path, {"run": "fixture"}, resume=True)
    result = resumed.replay_result()
    assert result == {"selected": "baseline"}
    result["selected"] = "external mutation"
    resumed.finish()
    with pytest.raises(RuntimeError, match="cannot dispatch"):
        resumed.call({"prompt": "extra"}, lambda: pytest.fail("must not dispatch"))
    with pytest.raises(ValueError, match="unconsumed"):
        resumed.replay_result()
    assert path.read_bytes() == original


def test_terminal_cannot_skip_unconsumed_or_interrupted_calls(tmp_path):
    path = tmp_path / "journal.json"
    journal = SearchJournal(path, {})
    journal.call({}, lambda: "first")
    with pytest.raises(ValueError, match="consuming"):
        SearchJournal(path, {}, resume=True).complete({})
    with pytest.raises(ConnectionError):
        journal.call({"second": True}, lambda: (_ for _ in ()).throw(ConnectionError()))
    with pytest.raises(ValueError, match="consuming"):
        journal.complete({})


@pytest.mark.parametrize("terminal,status", [([], "complete"), ({}, "pending")])
def test_digest_valid_but_invalid_terminal_state_is_rejected(tmp_path, terminal, status):
    path = tmp_path / "journal.json"
    state = {
        "identity": {},
        "calls": [{"request": {}, "status": status, "result": "answer"}],
        "terminal": terminal,
    }
    write_json(path, {"state": state, "digest": digest(state)})
    with pytest.raises(ValueError, match="Terminal search result"):
        SearchJournal(path, {}, resume=True)
