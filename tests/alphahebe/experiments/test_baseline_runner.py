"""Baseline runner resolution, envelope construction and arm dispatch."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.experiments import load_spec
from alphahebe.experiments.config import SpecificationError, task_ids
from alphahebe.experiments.runner import (
    _agent_material,
    _envelope_kwargs,
    _optimize_config,
    run_baseline,
)
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from tests.alphahebe.experiments.test_baseline_config import ALE_NONE, ale_model_arm

IMAGE = "sha256:" + "0" * 64
BASE = "http://127.0.0.1:8000/v1"


def resolved_none_config() -> dict:
    config = json.loads(json.dumps(ALE_NONE))
    config["harness"]["image"] = IMAGE
    config["harness"].pop("image_env", None)
    config["model"]["api_base"] = BASE
    config["model"].pop("api_base_env", None)
    return config


def test_agent_material_requires_resolved_inputs(monkeypatch) -> None:
    monkeypatch.delenv("PI_HARNESS_IMAGE", raising=False)
    spec = load_spec(resolved_none_config())
    material = _agent_material(spec)
    assert material == {
        "name": "pi",
        "version": "model-deployment-v1",
        "config": {
            "image": IMAGE,
            "model": "Qwen/Qwen3.6-35B-A3B",
            "api_base": BASE,
            "timeout": 3600,
            "system_prompt": "Solve the task.",
        },
    }
    config = resolved_none_config()
    config["harness"]["image"] = None
    spec = load_spec(config)
    with pytest.raises(SpecificationError, match="PI_HARNESS_IMAGE"):
        _agent_material(spec)
    config = resolved_none_config()
    config["harness"]["image"] = "localhost/diana-native:1"
    with pytest.raises(SpecificationError, match="sha256"):
        _agent_material(load_spec(config))


def test_envelope_kwargs_split_ale_bench_by_seed_authority() -> None:
    spec = load_spec(resolved_none_config())
    search = _envelope_kwargs(spec, "search", credentials=True)
    promotion = _envelope_kwargs(spec, "promotion", credentials=True)
    assert search["configuration"]["scorer_config"]["evaluation_mode"] == "public"
    assert promotion["configuration"]["scorer_config"]["evaluation_mode"] == "private"
    assert search["credential_env"] == {"api_key": "OPENAI_API_KEY"}
    assert search["configuration"]["benchmark_config"]["problem_ids"] == ["ahc027", "ahc026"]
    assert search["imports"] == ("alphahebe.integrations.diana.benchmarks.ale_bench",)
    local = _envelope_kwargs(spec, "training", credentials=False)
    assert "credential_env" not in local


def test_envelope_kwargs_route_hle_target_and_judge_credentials_separately() -> None:
    config = resolved_none_config()
    config["benchmark"] = {
        "name": "hle_verified",
        "config": {"max_tasks": 4},
        "scorer_config": {"judge_model": "gpt-5-mini"},
    }
    config["proposer"] = {"api_key_env": "JUDGE_API_KEY"}
    kwargs = _envelope_kwargs(load_spec(config), "promotion", credentials=True)
    assert kwargs["credential_env"] == {"api_key": "OPENAI_API_KEY"}
    assert kwargs["scorer_credential_env"] == {"api_key": "JUDGE_API_KEY"}


def test_hle_judge_credential_falls_back_to_the_target_model() -> None:
    config = resolved_none_config()
    config["model"]["api_key_env"] = "MODEL_KEY"
    config["benchmark"] = {
        "name": "hle_verified",
        "config": {"max_tasks": 4},
        "scorer_config": {"judge_model": "gpt-5-mini"},
    }
    config["proposer"] = {}
    kwargs = _envelope_kwargs(load_spec(config), "promotion", credentials=True)
    assert kwargs["credential_env"] == {"api_key": "MODEL_KEY"}
    assert kwargs["scorer_credential_env"] == {"api_key": "MODEL_KEY"}


def test_evox_authorities_share_one_inventory_with_forced_modes(tmp_path) -> None:
    repository = tmp_path / "skydiscover"
    repository.mkdir()
    config = resolved_none_config()
    config["benchmark"] = {
        "name": "evox_problems",
        "config": {
            "repository_path": str(repository),
            "revision": "0bc83643672d4f68a5f89998617a639d85e7318b",
            "problems": [
                {"id": "third_autocorr_ineq", "path": "benchmarks/math/third_autocorr_ineq"},
                {"id": "ackley", "path": "benchmarks/math/ackley"},
            ],
        },
    }
    config["algorithm"] = {"name": "gepa", "optimizer": {"steps": 1}}
    config["proposer"] = {"model": "gpt-5.6", "api_base": BASE}
    spec = load_spec(config)
    assert task_ids(spec, "search") == ("evox_third_autocorr_ineq", "evox_ackley")
    assert task_ids(spec, "promotion") == ("evox_third_autocorr_ineq", "evox_ackley")
    optimize_config = _optimize_config(spec)
    from alphahebe.integrations.diana.optimize import _envelopes

    search, promotion = _envelopes(optimize_config)
    assert [item["mode"] for item in search.configuration["benchmark_config"]["problems"]] == [
        "train",
        "train",
    ]
    assert [item["mode"] for item in promotion.configuration["benchmark_config"]["problems"]] == [
        "test",
        "test",
    ]


def test_optimize_config_gepa_satisfies_the_frozen_split_contract() -> None:
    from alphahebe.integrations.diana.optimize import _envelopes

    config = resolved_none_config()
    config["algorithm"] = {"name": "gepa", "optimizer": {"steps": 2}}
    config["proposer"] = {"model": "gpt-5.6", "api_base": BASE}
    spec = load_spec(config)
    optimize_config = _optimize_config(spec)
    assert optimize_config["method"] == "gepa"
    assert optimize_config["artifact"] == {"kind": "configuration", "agent": _agent_material(spec)}
    assert optimize_config["optimizer"]["reflection"]["model"] == "gpt-5.6"
    assert _envelopes(optimize_config) == [
        EvaluationEnvelope(**optimize_config["search"]),
        EvaluationEnvelope(**optimize_config["promotion"]),
    ]


@pytest.fixture
def extension_repository(tmp_path) -> Path:
    workspace = tmp_path / "extension"
    workspace.mkdir()
    (workspace / "candidate.ts").write_text("export default function (pi) {}\n")
    for command in (
        ("init", "--quiet"),
        ("add", "candidate.ts"),
        (
            "-c",
            "user.name=Hebe",
            "-c",
            "user.email=hebe@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "baseline",
        ),
    ):
        subprocess.run(["git", "-C", str(workspace), *command], check=True)
    return workspace


def _meta_config(workspace: Path) -> dict:
    config = resolved_none_config()
    config["harness"]["source"] = {"workspace": str(workspace), "entrypoint": "candidate.ts"}
    config["algorithm"] = {"name": "meta_harness", "optimizer": {"objective": "Improve."}}
    config["proposer"] = {"model": "gpt-5.6", "api_base": BASE}
    return config


def test_optimize_config_meta_harness_pins_the_tracked_revision(extension_repository: Path) -> None:
    from alphahebe.integrations.diana.optimize import _envelopes

    revision = subprocess.check_output(
        ["git", "-C", str(extension_repository), "rev-parse", "HEAD"], text=True
    ).strip()
    optimize_config = _optimize_config(load_spec(_meta_config(extension_repository)))
    assert optimize_config["artifact"]["revision"] == revision
    assert optimize_config["optimizer"]["proposer"]["timeout_seconds"] == 600.0
    _envelopes(optimize_config)


def test_meta_harness_rejects_dirty_workspaces(extension_repository: Path) -> None:
    (extension_repository / "notes.txt").write_text("stray\n")
    with pytest.raises(SpecificationError, match="clean"):
        _optimize_config(load_spec(_meta_config(extension_repository)))


def test_meta_harness_rejects_extra_tracked_files(extension_repository: Path) -> None:
    (extension_repository / "extra.ts").write_text("export {};\n")
    subprocess.run(["git", "-C", str(extension_repository), "add", "extra.ts"], check=True)
    with pytest.raises(SpecificationError, match="one tracked source file"):
        _optimize_config(load_spec(_meta_config(extension_repository)))


def test_meta_harness_rejects_non_repositories_and_enclosing_repositories(tmp_path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "candidate.ts").write_text("export default function (pi) {}\n")
    with pytest.raises(SpecificationError, match="not a usable git repository"):
        _optimize_config(load_spec(_meta_config(plain)))
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "nested").mkdir()
    (parent / "nested" / "candidate.ts").write_text("export default function (pi) {}\n")
    for command in (
        ("init", "--quiet"),
        ("add", "."),
        ("-c", "user.name=X", "-c", "user.email=x@y.invalid", "commit", "--quiet", "-m", "init"),
    ):
        subprocess.run(["git", "-C", str(parent), *command], check=True)
    with pytest.raises(SpecificationError, match="standalone"):
        _optimize_config(load_spec(_meta_config(parent / "nested")))


def test_model_arm_wires_the_trainer_harness_per_algorithm(tmp_path, monkeypatch) -> None:
    """GRPO uses the native single-turn sampler; SFT keeps the checkpoint harness."""
    import alphahebe.control.model as control_model
    import alphahebe.experiments.runner as runner_module
    import alphahebe.integrations.apollo.jobs as jobs
    import alphahebe.integrations.diana.model_evaluation as model_evaluation
    from alphahebe.artifacts.model import ModelCheckpoint
    from alphahebe.integrations.diana.model_config import ModelHarnessConfig

    checkpoint_directory = tmp_path / "checkpoint"
    checkpoint_directory.mkdir()
    (checkpoint_directory / "config.json").write_text("{}\n")
    (checkpoint_directory / "tokenizer.json").write_text("{}\n")
    checkpoint = ModelCheckpoint.capture(
        checkpoint_directory,
        format="huggingface-safetensors-full",
        tokenizer_files=("tokenizer.json",),
        template_files=("tokenizer.json",),
    )
    exports = []

    def stub_export(repository, version_id, path):
        exports.append((version_id, str(path)))
        return path

    monkeypatch.setattr(runner_module, "export_model", stub_export)
    monkeypatch.setattr(
        "alphahebe.integrations.huggingface.capture_checkpoint", lambda path: checkpoint
    )

    wiring = {}

    class StubEvaluator:
        def __init__(self, repository, output_root, envelope, **kwargs):
            wiring["evaluator_harness"] = kwargs["harness"]
            wiring["evaluator_task_ids"] = kwargs["task_ids"]
            wiring["evaluator_sampling"] = {
                name: kwargs[name] for name in ("max_new_tokens", "temperature", "seed", "device")
            }
            wiring["evaluator_runtime"] = {
                name: kwargs[name] for name in ("python", "gpu", "library_path")
            }

    class StubTrainer:
        def __init__(self, python, output_root, envelope, **kwargs):
            wiring["trainer_harness"] = kwargs["harness"]
            wiring["trainer_gpu"] = kwargs["gpu"]

    class StubController:
        def __init__(self, repository, trainer, evaluator):
            wiring["evaluator_is_stub"] = isinstance(evaluator, StubEvaluator)

        def run(self, run_id, request):
            wiring["request"] = request
            version = SimpleNamespace(version_id="candidate-version")
            return SimpleNamespace(
                training_execution_id="execution",
                selected_version=version,
                candidate_versions=(version,),
                decision=SimpleNamespace(
                    outcome="promoted",
                    reason="candidate",
                    incumbent_execution_id="incumbent",
                    candidate_execution_id="candidate",
                ),
            )

    monkeypatch.setattr(model_evaluation, "DianaModelEvaluator", StubEvaluator)
    monkeypatch.setattr(jobs, "ApolloTrainingBackend", StubTrainer)
    monkeypatch.setattr(control_model, "ModelOptimizationController", StubController)

    for algorithm, trainer_harness_name in (("grpo", None), ("sft", "hebe_local_model")):
        wiring.clear()
        exports.clear()
        config = ale_model_arm(algorithm, checkpoint=checkpoint_directory)
        spec = load_spec(config)
        output = tmp_path / f"run-{algorithm}"
        experiment = run_baseline(spec, output)
        if trainer_harness_name is None:
            assert wiring["trainer_harness"] is None
        else:
            assert isinstance(wiring["trainer_harness"], ModelHarnessConfig)
            assert wiring["trainer_harness"].name == trainer_harness_name
        assert isinstance(wiring["evaluator_harness"], ModelHarnessConfig)
        assert wiring["evaluator_harness"].name == "hebe_local_model"
        assert wiring["trainer_gpu"] == "0"
        assert wiring["evaluator_sampling"] == {
            "max_new_tokens": spec.training.max_new_tokens,
            "temperature": spec.training.temperature,
            "seed": spec.training.seed,
            "device": spec.training.device,
        }
        assert wiring["evaluator_runtime"] == {
            "python": spec.training.python,
            "gpu": spec.training.gpu,
            "library_path": spec.training.library_path,
        }
        assert exports == [("candidate-version", str(output / "exported-model"))]
        assert "exported_candidate" not in experiment["result"]["artifacts"]
        assert wiring["request"].algorithm == algorithm
        assert wiring["request"].checkpoint.policy == checkpoint.policy
        assert experiment["result"]["algorithm"] == algorithm
        assert (output / "summary.json").is_file()
        assert (output / "experiment.json").is_file()


def test_evaluation_arm_records_history_and_report(tmp_path, monkeypatch) -> None:
    import alphahebe.experiments.runner as runner_module

    executed = {}

    class StubExecutor:
        def __init__(self, root, envelope):
            self.root = Path(root)
            self.envelope = envelope
            self.identity = {"executor": "stub"}

        def execute(self, payload, *, candidate_id):
            executed["candidate_id"] = candidate_id
            executed["digest"] = hashlib.sha256(payload.content).hexdigest()
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=executed["digest"],
                score=0.75,
                rewards=(0.75,),
                successes=(False,),
                cost=ExecutionCost(prompt_tokens=10, completion_tokens=5, wall_seconds=1.0),
            )

    monkeypatch.setattr(runner_module, "DianaExecutor", StubExecutor)
    spec = load_spec(resolved_none_config())
    experiment = run_baseline(spec, tmp_path / "run")
    assert executed["candidate_id"] == "baseline"
    assert experiment["result"]["score"] == 0.75
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["selected_version"]
    report = json.loads((tmp_path / "run" / "experiment.json").read_text())
    assert report["spec"]["algorithm"]["name"] == "none"
    assert (tmp_path / "run" / "selected" / "manifest.json").is_file()
    assert (tmp_path / "run" / "private" / "history-access").is_file()


def test_evaluation_arm_rejects_resume(tmp_path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(ValueError, match="linked replays"):
        run_baseline(load_spec(resolved_none_config()), output, resume=True)


def test_proposer_endpoint_is_required_for_optimization_arms(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    config = resolved_none_config()
    config["algorithm"] = {"name": "gepa", "optimizer": {"steps": 1}}
    config["proposer"] = {"model": "gpt-5.6"}
    with pytest.raises(SpecificationError, match="proposer endpoint"):
        _optimize_config(load_spec(config))


def test_model_arm_exports_the_selected_version_not_the_final_candidate(
    tmp_path, monkeypatch
) -> None:
    """Retained/rejected gates must not leave a rejected model as the deliverable."""
    import alphahebe.control.model as control_model
    import alphahebe.experiments.runner as runner_module
    import alphahebe.integrations.apollo.jobs as jobs
    import alphahebe.integrations.diana.model_evaluation as model_evaluation
    from alphahebe.artifacts.model import ModelCheckpoint

    checkpoint_directory = tmp_path / "checkpoint"
    checkpoint_directory.mkdir()
    (checkpoint_directory / "config.json").write_text("{}\n")
    (checkpoint_directory / "tokenizer.json").write_text("{}\n")
    checkpoint = ModelCheckpoint.capture(
        checkpoint_directory,
        format="huggingface-safetensors-full",
        tokenizer_files=("tokenizer.json",),
        template_files=("tokenizer.json",),
    )
    exports = []

    def stub_export(repository, version_id, path):
        exports.append((version_id, str(path)))
        return path

    monkeypatch.setattr(runner_module, "export_model", stub_export)
    monkeypatch.setattr(
        "alphahebe.integrations.huggingface.capture_checkpoint", lambda path: checkpoint
    )

    class StubEvaluator:
        def __init__(self, repository, output_root, envelope, **kwargs):
            pass

    class StubTrainer:
        def __init__(self, python, output_root, envelope, **kwargs):
            pass

    incumbent = SimpleNamespace(version_id="incumbent-version")
    candidate = SimpleNamespace(version_id="candidate-version")

    class StubController:
        def __init__(self, repository, trainer, evaluator):
            pass

        def run(self, run_id, request):
            return SimpleNamespace(
                training_execution_id="execution",
                selected_version=incumbent,
                candidate_versions=(incumbent, candidate),
                decision=SimpleNamespace(
                    outcome="retained",
                    reason="candidate failed the promotion gate",
                    incumbent_execution_id="incumbent-execution",
                    candidate_execution_id="candidate-execution",
                ),
            )

    monkeypatch.setattr(model_evaluation, "DianaModelEvaluator", StubEvaluator)
    monkeypatch.setattr(jobs, "ApolloTrainingBackend", StubTrainer)
    monkeypatch.setattr(control_model, "ModelOptimizationController", StubController)

    config = ale_model_arm("sft", checkpoint=checkpoint_directory)
    spec = load_spec(config)
    output = tmp_path / "run-retained"
    experiment = run_baseline(spec, output)
    assert exports == [
        ("incumbent-version", str(output / "exported-model")),
        ("candidate-version", str(output / "exported-candidate")),
    ]
    assert experiment["result"]["selected_version"] == "incumbent-version"
    assert experiment["result"]["candidate_version"] == "candidate-version"
    assert experiment["result"]["decision"]["outcome"] == "retained"
    artifacts = experiment["result"]["artifacts"]
    assert artifacts["exported_model"] == str(output / "exported-model")
    assert artifacts["exported_candidate"] == str(output / "exported-candidate")
