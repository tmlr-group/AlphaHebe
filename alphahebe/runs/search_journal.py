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
        if path.exists():
            if not resume:
                raise FileExistsError("Search journal exists; use explicit resume")
            saved = json.loads(path.read_text())
            self.state = saved["state"]
            if digest(self.state) != saved["digest"]:
                raise ValueError("Search journal digest mismatch")
            if self.state["identity"] != json.loads(json.dumps(identity)):
                raise ValueError("Search resume identity changed")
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
