"""The outer Diana deadline cleans native registrations after worker termination."""

import subprocess

import pytest

pytest.importorskip("psutil")

from alphadiana.harness import native_program

from alphahebe.integrations.diana.runtime import execution
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.pi import source_target


def test_outer_native_timeout_reaps_private_registry_even_after_killing_worker(
    tmp_path, monkeypatch
):
    events = []

    def owned_timeout(args, **kwargs):
        assert kwargs["terminate_grace"] == 0
        kwargs["on_spawn"](99999999)
        events.append("worker-group-settled")
        raise subprocess.TimeoutExpired("synthetic-worker", kwargs["timeout"])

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
    monkeypatch.setattr(execution, "run_process_group", owned_timeout)
    evidence = executor.execute(
        DianaAgentConfigCodec().dump({"name": "synthetic", "version": "1", "config": {}}),
        candidate_id="synthetic",
    )
    assert evidence.status == "failed"
    assert events[0] == "worker-group-settled"
    assert events[-1].name == "source-processes"
    registry = events[-2]
    assert registry.name == "native-processes"
    assert registry.parent.parent == executor.root
    assert not list(executor.root.rglob("request.json"))
