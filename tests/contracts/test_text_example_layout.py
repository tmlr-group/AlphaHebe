"""Task launchers select their workload without dispatching a model or evaluator."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "ale_bench",
    "ahc027",
    "circle_packing",
    "third_autocorr_ineq",
    "sums_diffs_finite_sets",
    "integer_reasoning",
    "gsm8k",
    "arithmetic",
    "harness_marker",
}


def test_only_text_tasks_and_shared_support_are_public_examples():
    folders = {
        p.name for p in (ROOT / "examples").iterdir() if p.is_dir() and p.name != "__pycache__"
    }
    assert folders == TASKS | {"_shared"}
    assert all((ROOT / "examples" / task / "README.md").is_file() for task in TASKS)


@pytest.mark.parametrize(
    "task", ["circle_packing", "third_autocorr_ineq", "sums_diffs_finite_sets"]
)
@pytest.mark.parametrize("method", ["gepa", "meta_harness", "textgrad", "skillopt", "aflow"])
def test_launcher_binds_task_method_and_forwards_deployment_inputs(tmp_path, task, method):
    interpreter = tmp_path / "python"
    interpreter.write_text(
        "#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    interpreter.chmod(0o755)
    script = ROOT / "examples" / task / f"run_{method}.sh"
    result = subprocess.run(
        ["bash", str(script), "--model", "caller-model", "--output", "caller-output"],
        cwd=tmp_path,
        env={**os.environ, "PYTHON": str(interpreter)},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    args = json.loads(result.stdout)
    assert args[:3] == [
        "-I",
        str(ROOT / "examples/_shared/skydiscover/sky_discover_matrix.py"),
        "run",
    ]
    assert args[args.index("--task") + 1] == task
    assert args[args.index("--method") + 1] == method
    assert args[-4:] == ["--model", "caller-model", "--output", "caller-output"]
