"""Monotonic execution budgets, separate from frozen evaluator identity."""

import math
import time


class Deadline:
    def __init__(self, timeout_s: float | None):
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be positive and finite")
        self.expires = None if timeout_s is None else time.monotonic() + timeout_s

    def kwargs(self) -> dict:
        if self.expires is None:
            return {}
        remaining = self.expires - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Execution deadline exhausted before dispatch")
        return {"timeout_s": remaining}
