"""Adapters for provider-owned evidence collection contracts."""

from time import monotonic


class PostcheckDeadlineCollector:
    """Adapt a collector without ``timeout_s`` to controlled search.

    The deadline is checked after the provider returns; this cannot interrupt
    a blocked call. Use a timeout-aware provider for hard cancellation.
    """

    def __init__(self, collector):
        self.collector = collector

    def collect(self, version, candidate_id, *, timeout_s=None):
        start = monotonic()
        evidence = self.collector.collect(version, candidate_id)
        if timeout_s is not None and monotonic() - start > timeout_s:
            raise TimeoutError("Provider evidence collector exceeded its advisory deadline")
        return evidence
