"""Budget validation and unsupported execution boundaries fail closed."""

from types import SimpleNamespace

import pytest

from alphahebe._internal.deadline import Deadline
from alphahebe.artifacts import ArtifactVersion
from alphahebe.optimization.lifecycle.controller import _collect_evidence


@pytest.mark.parametrize("timeout", [True, False, 0, -1, float("nan"), float("inf"), "1"])
def test_deadline_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="positive and finite"):
        Deadline(timeout)


def test_exhausted_budget_does_not_dispatch(monkeypatch):
    import alphahebe._internal.deadline as deadlines

    clock = [0.0]
    monkeypatch.setattr(deadlines, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    deadline = Deadline(10)
    clock[0] = 10

    class Collector:
        def collect(self, *args, **kwargs):
            pytest.fail("Exhausted execution must not dispatch")

    evidence = _collect_evidence(
        Collector(), ArtifactVersion("v", None, "ref", "digest"), "trial", deadline=deadline
    )
    assert evidence.status == "failed"
    assert "TimeoutError" in evidence.error


def test_unsupported_collector_cannot_silently_ignore_deadline():
    class Collector:
        def collect(self, version, candidate_id):
            pytest.fail("A collector without deadline support must not execute")

    evidence = _collect_evidence(
        Collector(), ArtifactVersion("v", None, "ref", "digest"), "trial", deadline=Deadline(10)
    )
    assert evidence.status == "failed"
    assert "TypeError" in evidence.error
