"""Exercise the official launcher with info-only Podman and constructed solver/scorer.

The real CLI, scorer preflight, task loading and fixed-solution lifecycle run in
an isolated child interpreter. Pi configuration/generation, Diana execution and
container scoring use constructed boundaries. This is not container qualification.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[4]
LAUNCHER = ROOT / "examples/skydiscover_math_optimization/circle_packing/run_naive.sh"
TASKS = ("circle_packing", "third_autocorr_ineq", "sums_diffs_finite_sets")


def _fixture_main():
    """Test-only PYTHON wrapper; never replace the CLI or run_solution itself."""
    from alphadiana.benchmarks.skydiscover.problems import EvoXProblemsScorer
    from alphadiana.harness.base import AgentResponse
    from alphadiana.harness.pi import agent as pi
    from alphadiana.scorer.base import ScoreResult

    from alphahebe.integrations.diana.optimization import solution
    from alphahebe.integrations.diana.runtime import native
    from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
    from alphahebe.workflows.baselines import cli, runner

    assert sys.argv[1] == "-I"
    assert Path(sys.argv[2]) == ROOT / "scripts/run_baseline.py"
    catalog = cli._task_catalog()
    catalog.REVISION = subprocess.check_output(
        ["git", "-C", os.environ["SKYDISCOVER_ROOT"], "rev-parse", "HEAD"], text=True
    ).strip()
    cli._task_catalog = lambda: catalog
    if os.environ.get("HEBE_TEST_PODMAN_AVAILABLE") == "0":
        # Model the missing-tool case explicitly, even on Linux hosts which
        # actually have /usr/bin/podman installed. Other executable lookups stay real.
        real_which = catalog.shutil.which
        catalog.shutil.which = lambda name, *a, **kw: (
            None if name == "podman" else real_which(name, *a, **kw)
        )

    def completion(url):
        receipt = Path(os.environ["OUTPUT"]) / "scorer-preflight.json"
        assert json.loads(receipt.read_text())[0]["backend"] == "podman"
        request = Request(url, data=b"{}", headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    class Pi:
        def setup(self, config):
            self.url = config["api_base"] + "/chat/completions"

        def solve(self, task):
            assert task.ground_truth is None
            return AgentResponse(answer=completion(self.url))

        def teardown(self):
            pass

    class Evaluation:
        def __init__(self, root, envelope):
            self.identity = {"executor": "constructed launcher fixture"}

        def execute(self, payload, *, candidate_id):
            # Keep the real legacy evaluation arm, exclusive mkdir and history.
            assert (Path(os.environ["OUTPUT"]) / "history/run.sqlite3").is_file()
            completion(os.environ["OPENAI_BASE_URL"] + "/chat/completions")
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=hashlib.sha256(payload.content).hexdigest(),
                score=1.0,
                rewards=(1.0,),
                successes=(True,),
                cost=ExecutionCost(prompt_tokens=1, completion_tokens=1),
            )

    runner.DianaExecutor = Evaluation
    native.validate_target_config = lambda material: None
    solution.validate_target_config = lambda material: None
    pi.PiAgent = Pi
    EvoXProblemsScorer.score = lambda self, task, response: ScoreResult(
        True, 1.0, None, response.answer
    )
    return cli.main(sys.argv[3:])


@pytest.fixture
def launcher(tmp_path):
    upstream = tmp_path / "upstream"
    for task in TASKS:
        problem = upstream / "benchmarks/math" / task
        container = problem / "evaluator"
        container.mkdir(parents=True)
        (problem / "initial_program.py").write_text("seed = 0\n")
        (problem / "evaluator.py").write_text("# Native verifier is not selected.\n")
        (container / "Dockerfile").write_text("FROM scratch\n")
        (container / "evaluate.sh").write_text("exit 97\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
    ):
        subprocess.run(["git", *args], cwd=upstream, check=True, capture_output=True)

    python = tmp_path / "fixture-python"
    python.write_text(
        "#!/bin/sh\nexec "
        + shlex.join([sys.executable, "-I", str(Path(__file__).resolve())])
        + ' "$@"\n'
    )
    python.chmod(0o700)
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(
                (self.path, self.rfile.read(int(self.headers.get("Content-Length", 0))))
            )
            payload = json.dumps({"choices": [{"message": {"content": "fixture candidate"}}]})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload.encode())

        do_GET = do_POST

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    output = tmp_path / "output with spaces"
    env = {
        **os.environ,
        "PATH": "/usr/bin:/bin",
        "PYTHON": str(python),
        "SKYDISCOVER_ROOT": str(upstream),
        "PI_BIN": "/bin/true",
        "WORK_ROOT": str(tmp_path / "work with spaces"),
        "OUTPUT": str(output),
        "MODEL": "fixture",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
        "OPENAI_API_KEY": "fixture",
        "SOLUTION_ROUNDS": "1",
        "HARNESS_BACKEND": "pi",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    }

    def invoke(
        *, podman, command="run", method="naive", resume=False, legacy=False, task="circle_packing"
    ):
        env["HEBE_TEST_PODMAN_AVAILABLE"] = "1" if podman else "0"
        if podman:
            binary = tmp_path / "bin/podman"
            binary.parent.mkdir(exist_ok=True)
            binary.write_text(
                '#!/bin/sh\nif [ "$*" = "info --format json" ]; then\n'
                "  printf '%s\\n' '{}'\n  exit 0\nfi\n"
                "echo 'Unexpected container operation' >&2\nexit 97\n"
            )
            binary.chmod(0o700)
            env["PATH"] = str(binary.parent) + ":/usr/bin:/bin"
        if legacy:
            recipe = tmp_path / "legacy.json"
            recipe.write_text(
                json.dumps(
                    {
                        "schema": "alphahebe.baseline-experiment.v1",
                        "harness": {
                            "name": "pi",
                            "config": {
                                "runtime": "process",
                                "pi_bin": "/bin/true",
                                "process_root": str(tmp_path / "legacy-processes"),
                            },
                        },
                        "model": {"name": "fixture", "api_base": env["OPENAI_BASE_URL"]},
                        "algorithm": {"name": "none"},
                    }
                )
            )
            argv = [
                str(python),
                "-I",
                str(ROOT / "scripts/run_baseline.py"),
                command,
                "--config",
                str(recipe),
                "--skydiscover-root",
                str(upstream),
                "--skydiscover-task",
                "math/circle_packing",
                "--output",
                str(output),
            ]
        else:
            script = LAUNCHER.parent.parent / task / f"run_{method}.sh"
            argv = ["/bin/bash", str(script), command]
        if resume:
            argv.append("--resume")
        return subprocess.run(
            argv,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )

    try:
        yield invoke, output, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.mark.parametrize("command", ["validate", "run"])
def test_official_launcher_missing_podman_starts_no_model(launcher, command):
    invoke, output, requests = launcher
    result = invoke(podman=False, command=command)
    assert result.returncode == 2, result.stderr
    assert "selects Podman" in result.stderr and "podman machine start" in result.stderr
    assert requests == []
    assert not output.exists()


@pytest.mark.parametrize("command", ["validate", "run"])
def test_official_launcher_fresh_output_retains_preflight(launcher, command):
    invoke, output, requests = launcher
    assert not output.exists()
    result = invoke(podman=True, command=command)
    assert result.returncode == 0, result.stderr
    assert json.loads((output / "scorer-preflight.json").read_text())[0]["backend"] == "podman"
    if command == "run":
        assert [row[0] for row in requests] == ["/v1/chat/completions"]
        assert json.loads((output / "experiment.json").read_text())["status"] == "complete"
    else:
        assert requests == []


@pytest.mark.parametrize("contents", ["empty", "receipt_only", "run"])
def test_official_launcher_existing_output_is_untouched(launcher, contents):
    invoke, output, requests = launcher
    output.mkdir()
    if contents != "empty":
        (output / "scorer-preflight.json").write_text('[{"original": true}]\n')
    if contents == "run":
        (output / "experiment.json").write_text('{"original": true}\n')
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    result = invoke(podman=True)
    assert result.returncode != 0
    assert "Fixed solution requires a fresh output directory" in result.stderr
    assert requests == []
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


@pytest.mark.parametrize("podman", [False, True])
def test_cli_legacy_fresh_output_is_owned_before_receipt(launcher, podman):
    invoke, output, requests = launcher
    result = invoke(podman=podman, legacy=True)
    if not podman:
        assert result.returncode == 2 and "selects Podman" in result.stderr
        assert requests == [] and not output.exists()
        return
    assert result.returncode == 0, result.stderr
    assert [row[0] for row in requests] == ["/v1/chat/completions"]
    assert json.loads((output / "scorer-preflight.json").read_text())[0]["backend"] == "podman"
    report = json.loads((output / "experiment.json").read_text())
    assert report["result"]["algorithm"] == "none"
    assert report["result"]["score"] == 1.0
    assert (output / "resolved-plan.json").is_file()


@pytest.mark.parametrize("task", TASKS)
def test_official_gepa_refused_resume_preserves_every_byte(launcher, task):
    invoke, output, requests = launcher
    output.mkdir()
    (output / "scorer-preflight.json").write_bytes(b'{"saved": "keep me"}\n')
    (output / "nested").mkdir()
    (output / "nested/marker.bin").write_bytes(b"\x00\xffunchanged\n")
    before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    result = invoke(podman=True, method="gepa", resume=True, task=task)
    assert result.returncode != 0
    assert "Resume requires the original resolved plan" in result.stderr
    assert "scorer_preflight" in result.stderr
    assert requests == []
    assert {
        p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()
    } == before
    assert sorted(p.relative_to(output) for p in output.rglob("*")) == sorted(
        [
            Path("scorer-preflight.json"),
            Path("nested"),
            Path("nested/marker.bin"),
        ]
    )


@pytest.mark.parametrize("command", ["validate", "run"])
@pytest.mark.parametrize("task", TASKS)
def test_official_gepa_missing_podman_starts_no_model(launcher, command, task):
    invoke, output, requests = launcher
    result = invoke(podman=False, method="gepa", command=command, task=task)
    assert result.returncode == 2 and "selects Podman" in result.stderr
    assert f"benchmarks/math/{task}/evaluator" in result.stderr
    assert requests == [] and not output.exists()


@pytest.mark.parametrize("task", TASKS)
def test_official_gepa_validate_retains_preflight(launcher, task):
    invoke, output, requests = launcher
    result = invoke(podman=True, method="gepa", command="validate", task=task)
    assert result.returncode == 0, result.stderr
    assert requests == []
    assert (output / "resolved-plan.json").is_file()
    receipt = json.loads((output / "scorer-preflight.json").read_text())[0]
    assert receipt["backend"] == "podman"
    assert receipt["evaluator"].endswith(f"benchmarks/math/{task}/evaluator")


if __name__ == "__main__":
    raise SystemExit(_fixture_main())
