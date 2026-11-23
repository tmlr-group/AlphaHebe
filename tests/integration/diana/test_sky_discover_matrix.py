"""The SkyDiscover matrix binds every optimizer to the same task evaluator."""

import subprocess
from argparse import Namespace

import pytest

from alphahebe.experiments.dispatch import prepare_plan
from alphahebe.experiments.unified import compile_config
from examples.text_opt_methods.harness_optimization.sky_discover_matrix import configuration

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
    raw = configuration(matrix_args, task, method)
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
        assert optimizer["mutable_paths"] == [["config", "system_prompt"]]

    agent = artifact["agent"]
    assert agent["name"] == "pi"
    assert agent["config"]["runtime"] == "podman"
    assert agent["config"]["image"] == matrix_args.pi_image
    assert agent["config"]["model"] == matrix_args.model
    assert agent["config"]["api_base"] == matrix_args.solver_api_base
    assert agent["config"]["max_tokens"] == matrix_args.solver_tokens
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
