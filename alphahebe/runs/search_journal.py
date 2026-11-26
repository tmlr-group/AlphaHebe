"""Ordered, identity-bound call journal for restartable local method sessions."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.runs.errors import RunPersistenceError


class SearchJournal:
    """Replay completed calls; an interrupted dispatch requires explicit reconciliation.

    Callers must hold the run's exclusive lock. This journal is controller-owned
    and must never be writable or mounted into a proposer workspace.
    """

    def __init__(self, path: Path, identity: dict, *, resume: bool = False):
        self.path = path
        self.cursor = 0
        self._terminal_consumed = False
        self._write_failed = False
        if path.exists():
            if not resume:
                raise FileExistsError("Search journal exists; use explicit resume")
            saved = json.loads(path.read_text())
            self.state = saved["state"]
            if digest(self.state) != saved["digest"]:
                raise ValueError("Search journal digest mismatch")
            if self.state["identity"] != json.loads(json.dumps(identity)):
                raise ValueError("Search resume identity changed")
            self._validate_terminal()
        else:
            if resume:
                raise FileNotFoundError("Search resume journal is missing")
            self._commit({"identity": identity, "calls": []})

    def _assert_usable(self) -> None:
        if self._write_failed:
            raise RunPersistenceError("Search journal write failed; reopen before continuing")

    def _commit(self, state: dict) -> None:
        try:
            write_json(self.path, {"state": state, "digest": digest(state)})
        except BaseException as error:
            # A write can fail after replacement but before directory sync. Reopen
            # to observe the durable state before replaying or dispatching a call.
            self._write_failed = True
            if isinstance(error, OSError):
                raise RunPersistenceError(str(error)) from error
            raise
        self.state = state

    def call(
        self,
        request: dict,
        execute: Callable[[], object],
        *,
        reconcile: Callable[[dict], dict | None] | None = None,
    ) -> object:
        """Replay a call, or recover its saved result through its durable owner.

        A reconciler must return ``{"request": request, "result": result}`` from
        the owner's durable records, or None when the dispatch remains unresolved.
        It may reconstruct deterministic controller state but must not repeat an
        unresolved external side effect. The owner validates that recovery; this
        journal validates the matching request and the JSON result before saving.
        """
        self._assert_usable()
        if reconcile is not None and not callable(reconcile):
            raise TypeError("Search reconciler must be callable")
        request = json.loads(json.dumps(request, allow_nan=False))
        calls = self.state["calls"]
        if self.cursor < len(calls):
            record = calls[self.cursor]
            if digest(record["request"]) != digest(request):
                raise ValueError("Search replay call differs from its recorded identity")
            if record["status"] != "complete":
                if record["status"] != "pending" or reconcile is None:
                    raise RuntimeError("Search dispatch is unresolved; refusing to repeat it")
                recovered = reconcile(json.loads(json.dumps(request)))
                if recovered is None:
                    raise RuntimeError("Search dispatch is unresolved; refusing to repeat it")
                if not isinstance(recovered, dict) or set(recovered) != {"request", "result"}:
                    raise ValueError("Search reconciliation requires a request and result mapping")
                recovered = json.loads(json.dumps(recovered, allow_nan=False))
                if digest(recovered["request"]) != digest(request):
                    raise ValueError("Search reconciliation differs from its recorded identity")
                return self._complete_call(record, recovered["result"])
            self.cursor += 1
            return json.loads(json.dumps(record["result"]))
        if "terminal" in self.state:
            raise RuntimeError("Completed search journal cannot dispatch new calls")
        record = {"request": request, "status": "pending"}
        self._commit({**self.state, "calls": [*calls, record]})
        result = execute()
        return self._complete_call(record, result)

    def _complete_call(self, record: dict, result: object) -> object:
        # Round-trip also rejects non-JSON results before they can be replayed.
        result = json.loads(json.dumps(result, allow_nan=False))
        calls = self.state["calls"].copy()
        calls[self.cursor] = {**record, "status": "complete", "result": result}
        self._commit({**self.state, "calls": calls})
        self.cursor += 1
        return json.loads(json.dumps(result))

    def finish(self):
        self._assert_usable()
        if self.cursor != len(self.state["calls"]):
            raise ValueError("Search replay ended before consuming its recorded calls")

    def _validate_terminal(self):
        if "terminal" in self.state and (
            not isinstance(self.state["terminal"], dict)
            or any(call["status"] != "complete" for call in self.state["calls"])
        ):
            raise ValueError("Terminal search result requires complete calls and a mapping")

    def complete(self, result: dict):
        """Atomically seal successful method output with its complete call history."""
        self.finish()
        if "terminal" in self.state:
            raise RuntimeError("Search terminal result is already recorded")
        if not isinstance(result, dict) or any(
            call["status"] != "complete" for call in self.state["calls"]
        ):
            raise ValueError("Terminal search result requires complete calls and a mapping")
        terminal = json.loads(json.dumps(result, allow_nan=False))
        self._commit({**self.state, "terminal": terminal})
        self._terminal_consumed = True

    def replay_result(self) -> dict | None:
        """Consume a sealed method journal without rerunning its control flow."""
        self._assert_usable()
        if "terminal" not in self.state:
            return None
        self._validate_terminal()
        if self.cursor != 0 or self._terminal_consumed:
            raise ValueError("Terminal replay requires an unconsumed method journal")
        self.cursor = len(self.state["calls"])
        self._terminal_consumed = True
        return json.loads(json.dumps(self.state["terminal"]))
