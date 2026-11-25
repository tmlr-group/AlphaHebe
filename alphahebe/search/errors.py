"""Search failures that carry an explicit terminal outcome."""


class OutputRetryExhausted(RuntimeError):
    """A stage used all permitted attempts without an admissible output."""

    def __init__(self, stage: str, attempts: int, *, logical_round: int | None = None):
        self.stage, self.attempts, self.logical_round = stage, attempts, logical_round
        location = f" in round {logical_round}" if logical_round is not None else ""
        super().__init__(
            f"{stage.capitalize()} output retries exhausted{location} after {attempts} attempts"
        )
