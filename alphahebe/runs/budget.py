"""Durable outer-run admission, separate from native method and solver meters.

The run owner holds its process lock. Reservations are saved before effects and
are never refunded for failures or unknown outcomes. Ordered call journals own
replay: they invoke this meter only when a new external call is dispatched.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.runs.errors import RunPersistenceError


@dataclass(frozen=True)
class RunBudget:
    search_measurements: int | None = None
    promotion_measurements: int | None = None
    reflection_calls: int | None = None
    proposer_calls: int | None = None
    diagnostics: int | None = None
    wall_seconds: float | None = None

    def __post_init__(self):
        for key, value in asdict(self).items():
            if value is None:
                continue
            if key == "wall_seconds":
                valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            else:
                valid = type(value) is int and value >= 0
            if not valid:
                raise ValueError(f"run_budget.{key} has an invalid limit")

    @classmethod
    def from_config(cls, raw):
        if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown run_budget fields or non-mapping configuration")
        return cls(**raw)

    def as_dict(self):
        return asdict(self)


class RunBudgetExceeded(RuntimeError):
    """An outer capacity or persistent deadline was exhausted before dispatch."""


class RunBudgetLedger:
    def __init__(self, path: Path, budget: RunBudget, identity: dict, *, resume=False):
        self.path, self.budget = Path(path), budget
        self._lock = threading.RLock()
        self._poisoned = False
        binding = {"limits": budget.as_dict(), "identity": identity}
        now = time.time()
        if resume:
            saved = json.loads(self.path.read_text())
            self.state = saved["state"]
            if saved["digest"] != digest(self.state) or self.state["binding"] != binding:
                raise ValueError("Run budget state or identity changed")
            if now < self.state["last_seen"]:
                raise ValueError("Wall clock moved backwards; cannot restore run deadline")
        else:
            if self.path.exists():
                raise FileExistsError("Run budget already exists; explicit resume is required")
            self.state = {
                "schema": "alphahebe.run-budget.v1",
                "binding": binding,
                "deadline": None if budget.wall_seconds is None else now + budget.wall_seconds,
                "last_seen": now,
                "reserved": {key: 0 for key in budget.as_dict() if key != "wall_seconds"},
            }
            self._save()
        expires = self.state["deadline"]
        self._monotonic_deadline = None if expires is None else time.monotonic() + (expires - now)

    def _save(self):
        try:
            write_json(self.path, {"state": self.state, "digest": digest(self.state)})
        except OSError as exc:
            self._poisoned = True
            raise RunPersistenceError(str(exc)) from exc

    def remaining(self, timeout_s=None):
        if timeout_s is not None and (
            type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be positive and finite")
        with self._lock:
            if self._poisoned:
                raise RunPersistenceError("Run budget persistence failed")
            limits = [] if timeout_s is None else [timeout_s]
            if self._monotonic_deadline is not None:
                limits.extend(
                    [
                        self._monotonic_deadline - time.monotonic(),
                        self.state["deadline"] - time.time(),
                    ]
                )
            if limits and min(limits) <= 0:
                raise RunBudgetExceeded("Outer run wall deadline exhausted")
            return min(limits) if limits else None

    def reserve(self, counter, amount=1, *, timeout_s=None):
        """Persist capacity before dispatch and return its bounded remaining time."""
        with self._lock:
            self.remaining(timeout_s)
            if counter not in self.state["reserved"] or type(amount) is not int or amount < 1:
                raise ValueError("Invalid run budget reservation")
            used = self.state["reserved"][counter] + amount
            limit = getattr(self.budget, counter)
            if limit is not None and used > limit:
                raise RunBudgetExceeded(f"Outer run {counter} exhausted before dispatch")
            now = time.time()
            if now < self.state["last_seen"]:
                raise RunBudgetExceeded("Wall clock moved backwards during the run")
            self.state["last_seen"] = now
            self.state["reserved"][counter] = used
            self._save()
            return self.remaining(timeout_s)

    def snapshot(self):
        with self._lock:
            return json.loads(json.dumps(self.state))
