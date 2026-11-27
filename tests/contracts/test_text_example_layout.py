"""The two experiment families own their complete entrypoints and task inputs."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MATH = ROOT / "examples/skydiscover_math_optimization"


def test_only_ale_and_skydiscover_math_are_public_examples():
    folders = {
        p.name for p in (ROOT / "examples").iterdir() if p.is_dir() and p.name != "__pycache__"
    }
    assert folders == {"ale_bench", "skydiscover_math_optimization"}
    for task in folders:
        assert (ROOT / "examples" / task / "README.md").is_file()
    assert not (ROOT / "examples/_shared").exists()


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
    result = subprocess.run(
        [
            "bash",
            str(MATH / task / f"run_{method}.sh"),
            "--model",
            "caller-model",
            "--output",
            "caller-output",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHON": str(interpreter)},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    args = json.loads(result.stdout)
    assert args[:3] == ["-I", str(MATH / "sky_discover_matrix.py"), "run"]
    assert args[args.index("--task") + 1] == task
    assert args[args.index("--method") + 1] == method
    assert args[-4:] == ["--model", "caller-model", "--output", "caller-output"]
