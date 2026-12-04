"""Hebe's killed evaluator must reclaim Diana's detached native descendants."""

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="native macOS ownership")


def test_outer_worker_timeout_reclaims_detached_protected_native_child(tmp_path):
    psutil = pytest.importorskip("psutil")
    process_root = tmp_path / "processes"
    process_root.mkdir(mode=0o700)
    process_root.chmod(0o700)
    marker = tmp_path / "detached.pid"
    executable = tmp_path / "pi-fixture"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, time\nfrom pathlib import Path\n"
        "child = subprocess.Popen(['/bin/sleep', '60'], start_new_session=True, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"Path({str(marker)!r}).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    executable.chmod(0o700)
    material = {
        "name": "pi",
        "version": "native-outer-cleanup-fixture",
        "config": {
            "runtime": "process",
            "pi_bin": str(executable),
            "process_root": str(process_root),
            "model": "fixture-no-model-request",
            "api_base": "http://127.0.0.1:1/v1",
            "timeout": 60,
            "max_tokens": 16,
        },
    }
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [{"id": "public", "problem": "fixture", "answer": "unused"}]
            },
            "task_retries": 0,
            "num_samples": 1,
        },
        timeout_seconds=30,
    )
    executor = DianaExecutor(tmp_path / "evaluations", envelope)
    stop = threading.Event()
    observed = []

    def witness():
        while not stop.wait(0.01):
            if marker.exists():
                try:
                    process = psutil.Process(int(marker.read_text()))
                    # SIP hides /bin/sleep's environment: cleanup must use ownership,
                    # not inherited environment inspection or the worker's group.
                    observed.append((process, process.environ(), os.getpgid(process.pid)))
                except (ValueError, psutil.NoSuchProcess):
                    continue
                return

    observer = threading.Thread(target=witness, daemon=True)
    sibling = subprocess.Popen(["/bin/sleep", "60"], start_new_session=True)
    observer.start()
    started = time.monotonic()
    try:
        evidence = executor.execute(
            DianaAgentConfigCodec().dump(material),
            candidate_id="outer-timeout",
            timeout_s=15,
        )
        assert evidence.status == "failed"
        assert "TimeoutExpired" in evidence.error
        assert time.monotonic() - started < 25
        assert observed, "native child was not observed before the outer deadline"
        child, environment, group = observed[0]
        assert environment == {}
        assert group == child.pid
        assert not child.is_running() or child.status() in {
            psutil.STATUS_ZOMBIE,
            psutil.STATUS_DEAD,
        }
        assert sibling.poll() is None
        assert not list((process_root / "leases").glob("*"))
        executions = list((tmp_path / "evaluations").iterdir())
        assert len(executions) == 1
        metadata = json.loads((executions[0] / "execution.json").read_text())
        assert 0 < metadata["worker_timeout_seconds"] <= 15
        assert not (executions[0] / "result.json").exists()
    finally:
        stop.set()
        observer.join(timeout=2)
        for child, *_ in observed:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        sibling.kill()
        sibling.wait(timeout=3)
