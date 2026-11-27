"""Run the documented example as a new process, then replay with no live service."""

import json
import subprocess
import sys
from pathlib import Path

from alphahebe.runs import RunRepository


def test_offline_example_search_promotion_and_service_free_replay(tmp_path):
    script = Path(__file__).parents[4] / "examples/basic/offline_source.py"
    output = tmp_path / "demo"
    completed = subprocess.run(
        [sys.executable, str(script), "--output", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["trial_count"] == 1 and summary["score"] == 1
    repository = RunRepository(output / "history")
    assert len(repository.list_versions("offline-source")) == 3
    assert len(repository.list_executions("offline-source")) == 3
    assert len(repository.list_promotions("offline-source")) == 1
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphahebe.integrations.diana.runtime.replay",
            str(output / "history"),
            summary["selected_execution"],
            str(output / "private/promotion.json"),
            "--output",
            str(output / "private/replay"),
            "--key",
            "new-process",
            "--trust-source",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert replay.returncode == 0, replay.stderr
    record = json.loads(replay.stdout)
    assert record["status"] == "complete"
    assert record["artifact_version_id"] == summary["selected_version"]
