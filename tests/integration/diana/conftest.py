"""Fresh-process artifact inspection/export/replay shared by both target kinds."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest


@pytest.fixture
def pi_circle_example():
    # Load just the example so clean-wheel tests do not import the source package
    # through an added repository PYTHONPATH or an installed examples namespace.
    path = (
        Path(__file__).resolve().parents[3]
        / "examples/skydiscover_math_optimization/circle_packing/run_native.py"
    )
    spec = importlib.util.spec_from_file_location("hebe_pi_circle_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def verify_fresh_history(tmp_path):
    def verify(repository, run_id, evaluation, *, source=False):
        def cli(*args):
            result = subprocess.run(
                [sys.executable, "-m", *map(str, args)],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=90,
            )
            assert result.returncode == 0, result.stderr
            return result.stdout

        history = json.loads(cli("alphahebe.runs", repository.root, "inspect", run_id))
        versions = history["versions"]
        assert len(versions) == 2
        assert versions[1]["parent_version_id"] == versions[0]["version_id"]
        private = tmp_path / "evaluation.json"
        private.write_text(json.dumps(asdict(evaluation)))
        for index, version in enumerate(versions):
            destination = tmp_path / f"export-{index}"
            cli("alphahebe.runs", repository.root, "export", version["version_id"], destination)
            assert (
                hashlib.sha256((destination / "payload.bin").read_bytes()).hexdigest()
                == version["artifact_digest"]
            )
            original = next(
                record
                for record in history["executions"]
                if record["artifact_version_id"] == version["version_id"]
            )
            options = ("--trust-source",) if source else ()
            replay = json.loads(
                cli(
                    "alphahebe.integrations.diana.runtime.replay",
                    repository.root,
                    original["execution_id"],
                    private,
                    "--output",
                    tmp_path / "replays-private",
                    "--key",
                    f"replay-{index}",
                    *options,
                )
            )
            assert replay["status"] == "complete"
            assert replay["replay_of_execution_id"] == original["execution_id"]
            assert replay["artifact_version_id"] == version["version_id"]
            assert replay["protected_evidence_ref"] is None
            assert replay["reproduction"]["artifact_rehydration"]["state"] == "available"
        assert len(repository.list_executions(run_id)) == len(history["executions"]) + 2

    return verify
