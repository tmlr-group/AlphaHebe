"""The SkyDiscover matrix binds every optimizer to the same task evaluator."""

import json
import subprocess
from argparse import Namespace

import pytest

from alphahebe.integrations.diana.harnesses.pi_workflow import INITIAL_PI_WORKFLOW
from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.workflows.baselines.dispatch import prepare_plan
from alphahebe.workflows.baselines.unified import compile_config
from examples.text_opt_methods.harness_optimization import sky_discover_matrix

TASKS = ("circle_packing", "third_autocorr_ineq", "sums_diffs_finite_sets")
METHODS = {
    "gepa": ("configuration", "reflection", "steps"),
    "meta_harness": ("source", "proposer", "iterations"),
    "aflow": ("configuration", "reflection", "rounds"),
    "skillopt": ("configuration", "reflection", "steps"),
    "textgrad": ("configuration", "reflection", "steps"),
}


@pytest.fixture(scope="module")
def matrix_args(tmp_path_factory):
    directory = tmp_path_factory.mktemp("sky-discover-matrix")
    workspace = directory / "pi-extension"
    workspace.mkdir()
    (workspace / "candidate.ts").write_text("export default function extension() {}\n")
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(["git", "add", "candidate.ts"], cwd=workspace, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Matrix Test",
            "-c",
            "user.email=matrix@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Add starter extension",
        ],
        cwd=workspace,
        check=True,
    )
    skydiscover = directory / "skydiscover"
    skydiscover.mkdir()
    aflow_root = directory / "aflow"
    aflow_root.mkdir()
    return Namespace(
        skydiscover=skydiscover,
        pi_image="sha256:" + "1" * 64,
        model="matrix-fixture",
        solver_api_base="http://solver.invalid/v1",
        optimizer_api_base="http://optimizer.invalid/v1",
        source_workspace=workspace,
        aflow_root=aflow_root,
        iterations=2,
        solver_tokens=512,
        reflection_tokens=256,
    )


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("method", METHODS)
def test_matrix_cell_resolves_native_method_and_original_verifier(matrix_args, task, method):
    raw = sky_discover_matrix.configuration(matrix_args, task, method)
    route, execution = prepare_plan(compile_config(raw))

    assert route == "native"
    assert execution["method"] == method
    assert execution["run_id"] == f"sky-discover-{task}-{method}"
    artifact = execution["artifact"]
    artifact_kind, model_role, iterations_key = METHODS[method]
    assert artifact["kind"] == artifact_kind
    optimizer = execution["optimizer"]
    assert optimizer[iterations_key] == matrix_args.iterations
    assert optimizer[model_role]["model"] == matrix_args.model
    assert optimizer[model_role]["base_url"] == matrix_args.optimizer_api_base
    if method == "meta_harness":
        assert artifact["workspace"] == str(matrix_args.source_workspace.resolve())
        assert artifact["entrypoint"] == "candidate.ts"
        assert optimizer["proposer"]["kind"] == "structured_chat"
    if method == "aflow":
        assert optimizer["root"] == str(matrix_args.aflow_root.resolve())
        assert optimizer["mutable_paths"] == [["config", "pi_workflow"]]
        assert optimizer["sample"] == 4
        assert optimizer["validation_rounds"] == 1

    agent = artifact["agent"]
    assert agent["name"] == "pi"
    assert agent["config"]["runtime"] == "podman"
    assert agent["config"]["image"] == matrix_args.pi_image
    assert agent["config"]["model"] == matrix_args.model
    assert agent["config"]["api_base"] == matrix_args.solver_api_base
    assert agent["config"]["max_tokens"] == matrix_args.solver_tokens
    if method == "aflow":
        assert agent["config"]["pi_workflow"] == INITIAL_PI_WORKFLOW
    else:
        assert "pi_workflow" not in agent["config"]
    if task == "third_autocorr_ineq":
        prompt = agent["config"]["system_prompt"]
        assert "Minimize raw C3" in prompt
        assert "combined_score is reference / C3 and must be maximized" in prompt

    path = f"benchmarks/math/{task}"
    for authority, mode in (("search", "train"), ("promotion", "test")):
        envelope = execution[authority]
        evaluation = envelope["configuration"]
        assert evaluation["benchmark_name"] == evaluation["scorer_name"] == "evox_problems"
        assert evaluation["num_samples"] == 1
        assert evaluation["benchmark_config"] == {
            "repository_path": str(matrix_args.skydiscover.resolve()),
            "revision": "700711ec4c37d0be677456f66d38461310c0bcf8",
            "problems": [
                {"id": task, "path": path, "evaluator": f"{path}/evaluator", "mode": mode},
            ],
        }
        assert envelope["imports"] == ("alphadiana.benchmarks.evox_problems",)
        assert envelope["credential_env"] == {"api_key": "SKYDISCOVER_SOLVER_API_KEY"}


@pytest.mark.parametrize(
    ("field", "diagnostic"),
    [("max_turns", "positive inherited max_turns"), ("candidate_root", "owns candidate paths")],
)
def test_matrix_workflow_rejects_invalid_solver_binding_before_output(
    matrix_args, tmp_path, field, diagnostic
):
    def invalidate(config):
        if field == "max_turns":
            config.pop(field)
        else:
            config[field] = str(tmp_path)

    raw = sky_discover_matrix.configuration(matrix_args, "circle_packing", "aflow")
    _, execution = prepare_plan(compile_config(raw))
    invalidate(raw["target"]["config"])
    with pytest.raises(ValueError, match=diagnostic):
        prepare_plan(compile_config(raw))

    invalidate(execution["artifact"]["agent"]["config"])
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match=diagnostic):
        run(execution, output)
    assert not output.exists()


@pytest.fixture
def matrix_cli(matrix_args, monkeypatch, tmp_path):
    from alphadiana.benchmarks.evox_problems import EvoXProblemsBenchmark

    monkeypatch.setattr(sky_discover_matrix, "verify_runtime", lambda: None)
    monkeypatch.setattr(EvoXProblemsBenchmark, "load_tasks", lambda self, config: [])
    output = tmp_path / "results"

    def call(command, method, *options):
        argv = [
            command,
            "--task",
            "circle_packing",
            "--method",
            method,
            "--output",
            str(output),
        ]
        for key, value in vars(matrix_args).items():
            argv.extend(("--" + key.replace("_", "-"), str(value)))
        argv.extend(options)
        return sky_discover_matrix.main(argv)

    return output, call


@pytest.mark.parametrize("unverified_source", ["missing", "changed"])
def test_matrix_cli_rejects_unverified_aflow_before_output(
    matrix_cli, tmp_path, capsys, unverified_source
):
    output, call = matrix_cli
    aflow_root = tmp_path / "unverified-aflow"
    if unverified_source == "changed":
        scripts = aflow_root / "scripts"
        scripts.mkdir(parents=True)
        (scripts / "optimizer.py").write_text("# Different upstream source\n")

    with pytest.raises(SystemExit) as error:
        call("validate", "aflow", "--aflow-root", str(aflow_root))

    assert error.value.code == 2
    diagnostic = "has no scripts directory" if unverified_source == "missing" else "pinned official"
    assert diagnostic in capsys.readouterr().err
    assert not output.exists()


def test_matrix_cli_freezes_executable_aflow_workflow_for_resume(matrix_cli, monkeypatch, capsys):
    from alphahebe.optimization.methods.text.aflow import upstream

    output, call = matrix_cli
    monkeypatch.setattr(
        upstream, "aflow_source_digest", lambda _: sky_discover_matrix.AFLOW_SOURCE_DIGEST
    )
    assert call("validate", "aflow") == 0
    plan_path = output / "circle_packing" / "aflow" / "execution-plan.json"
    recorded = json.loads(plan_path.read_bytes())
    config = recorded["configuration"]
    assert config["artifact"]["agent"]["config"]["pi_workflow"] == INITIAL_PI_WORKFLOW

    # A prompt-only result uses a different mutation surface and cannot be resumed.
    config["artifact"]["agent"]["config"].pop("pi_workflow")
    config["optimizer"]["mutable_paths"] = [["config", "system_prompt"]]
    plan_path.write_text(json.dumps(recorded))
    monkeypatch.setattr(sky_discover_matrix, "run_plan", lambda *a, **k: pytest.fail("dispatched"))
    with pytest.raises(SystemExit) as error:
        call("run", "aflow", "--resume")
    assert error.value.code == 2
    assert "Effective plan changed" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["validate", "run"])
def test_matrix_cli_preserves_existing_cell_without_resume(matrix_cli, monkeypatch, command):
    output, call = matrix_cli
    cell = output / "circle_packing" / "meta_harness"
    cell.mkdir(parents=True)
    recorded = cell / "execution-plan.json"
    recorded.write_text("existing plan\n")
    monkeypatch.setattr(sky_discover_matrix, "run_plan", lambda *a, **k: pytest.fail("dispatched"))

    with pytest.raises(SystemExit) as error:
        call(command, "meta_harness")

    assert error.value.code == 2
    assert list(cell.iterdir()) == [recorded]
    assert recorded.read_text() == "existing plan\n"


@pytest.mark.parametrize("changed_revision", [False, True])
def test_matrix_cli_checks_effective_plan_before_resume(
    matrix_cli, monkeypatch, capsys, changed_revision
):
    output, call = matrix_cli
    assert call("validate", "meta_harness") == 0
    cell = output / "circle_packing" / "meta_harness"
    recorded = cell / "execution-plan.json"
    if changed_revision:
        earlier = json.loads(recorded.read_bytes())
        earlier["configuration"]["artifact"]["revision"] = "0" * 40
        recorded.write_text(json.dumps(earlier))
    plan_bytes = recorded.read_bytes()
    runs = []

    def capture_run(plan, path, *, resume):
        runs.append((path, resume))

    monkeypatch.setattr(sky_discover_matrix, "run_plan", capture_run)

    if changed_revision:
        with pytest.raises(SystemExit) as error:
            call("run", "meta_harness", "--resume")
        assert error.value.code == 2
        assert "Effective plan changed" in capsys.readouterr().err
        assert runs == []
    else:
        assert call("run", "meta_harness", "--resume") == 0
        assert runs == [(cell, True)]
    assert recorded.read_bytes() == plan_bytes
