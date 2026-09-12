"""Ordered, identity-bound call journal for restartable local method sessions."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json


class SearchJournal:
    """Replay completed calls; an interrupted dispatch requires explicit reconciliation.

    Callers must hold the run's exclusive lock. This journal is controller-owned
    and must never be writable or mounted into a proposer workspace.
    """

    def __init__(self, path: Path, identity: dict, *, resume: bool = False):
        self.path = path
        self.cursor = 0
        self._terminal_consumed = False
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
            self.state = {"identity": identity, "calls": []}
            self._save()

    def _save(self):
        write_json(self.path, {"state": self.state, "digest": digest(self.state)})

    def call(self, request: dict, execute: Callable[[], object]) -> object:
        request = json.loads(json.dumps(request, allow_nan=False))
        calls = self.state["calls"]
        if self.cursor < len(calls):
            record = calls[self.cursor]
            if record["request"] != request:
                raise ValueError("Search replay call differs from its recorded identity")
            if record["status"] != "complete":
                raise RuntimeError("Search dispatch is unresolved; refusing to repeat it")
            self.cursor += 1
            return json.loads(json.dumps(record["result"]))
        if "terminal" in self.state:
            raise RuntimeError("Completed search journal cannot dispatch new calls")
        record = {"request": request, "status": "pending"}
        calls.append(record)
        self._save()
        result = execute()
        # Round-trip also rejects non-JSON results before they can be replayed.
        result = json.loads(json.dumps(result, allow_nan=False))
        record.update(status="complete", result=result)
        self._save()
        self.cursor += 1
        return json.loads(json.dumps(result))

    def finish(self):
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
        self.state["terminal"] = json.loads(json.dumps(result, allow_nan=False))
        self._save()
        self._terminal_consumed = True

    def replay_result(self) -> dict | None:
        """Consume a sealed method journal without rerunning its control flow."""
        if "terminal" not in self.state:
            return None
        self._validate_terminal()
        if self.cursor != 0 or self._terminal_consumed:
            raise ValueError("Terminal replay requires an unconsumed method journal")
        self.cursor = len(self.state["calls"])
        self._terminal_consumed = True
        return json.loads(json.dumps(self.state["terminal"]))
