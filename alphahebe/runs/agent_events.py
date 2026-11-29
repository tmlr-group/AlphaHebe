"""Controller-owned durable session trace, outside the optimizer workspace."""

from __future__ import annotations

import json
import os
from pathlib import Path

from alphahebe._internal.json_file import canonical, digest


class AgentEventLog:
    """Append events before dispatch; never overwrite an interrupted transcript."""

    def __init__(self, path: Path, *, resume: bool = False):
        self.path = path
        self._previous = ""
        self._sequence = 0
        if resume and path.exists():
            for line in path.read_text().splitlines():
                record = json.loads(line)
                saved_digest = record.pop("digest")
                if (
                    record["sequence"] != self._sequence
                    or record["previous"] != self._previous
                    or digest(record) != saved_digest
                ):
                    raise ValueError("Agent event transcript chain changed")
                self._sequence += 1
                self._previous = saved_digest
        self._stream = path.open("a" if resume else "x", encoding="utf-8")
        path.chmod(0o600)

    def append(self, event: dict):
        record = {"sequence": self._sequence, "previous": self._previous, "event": event}
        self._previous = digest(record)
        self._stream.write(canonical({**record, "digest": self._previous}).decode() + "\n")
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._sequence += 1

    def close(self):
        self._stream.close()
