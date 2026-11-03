"""The outer Diana deadline cleans native registrations after worker termination."""

import subprocess

import pytest

pytest.importorskip("psutil")

from alphadiana.engine import native_runtime as native_program

from alphahebe.integrations.diana import execution
from alphahebe.integrations.diana.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.pi import source_target


def test_outer_native_timeout_reaps_private_registry_even_after_killing_worker(
    tmp_path, monkeypatch
):
    events = []

    class Process:
        pid = 99999999  # Synthetic only; killpg below is replaced, never reaches the OS.

        def __init__(self, *args, **kwargs):
            self.calls = 0
            self.returncode = None

        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("synthetic-worker", timeout)
            self.returncode = -9
            return self.returncode

        def poll(self):
            return self.returncode

    monkeypatch.setattr(
        native_program,
        "cleanup_native_processes",
        lambda path: events.append(path),
        raising=False,
    )
    monkeypatch.setattr(source_target, "cleanup_source_processes", lambda path: events.append(path))
    executor = DianaExecutor(
        tmp_path / "private",
        EvaluationEnvelope(
            {"benchmark_name": "evox_native", "scorer_name": "evox_native"},
            timeout_seconds=10,
        ),
    )
    monkeypatch.setattr(execution.subprocess, "Popen", Process)
    monkeypatch.setattr(execution.os, "killpg", lambda *args: events.append("worker-group"))
    evidence = executor.execute(
        DianaAgentConfigCodec().dump({"name": "synthetic", "version": "1", "config": {}}),
        candidate_id="synthetic",
    )
    assert evidence.status == "failed"
    assert events[:2] == ["worker-group", "worker-group"]
    assert events[-1].name == "source-processes"
    registry = events[-2]
    assert registry.name == "native-processes"
    assert registry.parent.parent == executor.root
    assert not list(executor.root.rglob("request.json"))
