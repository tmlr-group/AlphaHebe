"""Failures of durable controller state must not become evaluation outcomes."""


class RunPersistenceError(OSError):
    """A canonical history, receipt or journal write did not complete."""
