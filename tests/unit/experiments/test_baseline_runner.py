"""Baseline runner resolution, envelope construction and arm dispatch."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.workflows.baselines import load_spec
from alphahebe.workflows.baselines.config import SpecificationError, task_ids
from alphahebe.workflows.baselines.runner import (
    _agent_material,
    _envelope_kwargs,
    _optimize_config,
    run_baseline,
)
from tests.unit.experiments.test_baseline_config import ALE_NONE, ale_model_arm

IMAGE = "sha256:" + "0" * 64
BASE = "http://127.0.0.1:8000/v1"


def test_baseline_script_prefers_installed_package(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    original = Path(__file__).resolve().parents[3] / "scripts" / "run_baseline.py"
    script = shutil.copyfile(original, scripts / original.name)
    adjacent = tmp_path / "alphahebe"
    adjacent.mkdir()
    (adjacent / "__init__.py").write_text("raise AssertionError('source shadowed installation')\n")

    result = subprocess.run(
        [sys.executable, "-I", str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "validate" in result.stdout


def resolved_none_config() -> dict:
    config = json.loads(json.dumps(ALE_NONE))
    config["harness"]["image"] = IMAGE
    config["harness"].pop("image_env", None)
    config["model"]["api_base"] = BASE
    config["model"].pop("api_base_env", None)
    return config


def test_baseline_binds_pi_ale_workspace_before_recording_evaluator_identity() -> None:
    recipe = resolved_none_config()
    response = EvaluationEnvelope(
        **_envelope_kwargs(load_spec(recipe), "promotion", credentials=False)
    )
    assert "submission_source" not in response.configuration["scorer_config"]

    recipe["harness"]["config"]["workspace_output_file"] = "solution.cpp"
    for authority, mode in (("search", "public"), ("promotion", "private")):
        workspace = EvaluationEnvelope(
            **_envelope_kwargs(load_spec(recipe), authority, credentials=False)
        )
        assert workspace.configuration["scorer_config"] == {
            **response.configuration["scorer_config"],
            "evaluation_mode": mode,
            "submission_source": "workspace",
        }
        if authority == "promotion":
            assert workspace.public_identity() != response.public_identity()
    assert "submission_source" not in recipe["benchmark"].get("scorer_config", {})

    recipe["benchmark"]["scorer_config"] = {"submission_source": "response"}
    with pytest.raises(ValueError, match="scorer_config.submission_source: workspace"):
        _envelope_kwargs(load_spec(recipe), "promotion", credentials=False)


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


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://user:password@example.test/v1",
        "user:password@example.test",
        "https://example.test/v1?api_key=secret",
        "https://example.test/v1#token=secret",
    ],
)
def test_agent_material_rejects_endpoint_credentials_before_persistence(endpoint) -> None:
    config = resolved_none_config()
    config["model"]["api_base"] = endpoint
    with pytest.raises(SpecificationError, match="URL|userinfo|query|fragment"):
        _agent_material(load_spec(config))


def test_envelope_kwargs_split_ale_bench_by_seed_authority() -> None:
    spec = load_spec(resolved_none_config())
    search = _envelope_kwargs(spec, "search", credentials=True)
    promotion = _envelope_kwargs(spec, "promotion", credentials=True)
    assert search["configuration"]["scorer_config"]["evaluation_mode"] == "public"
    assert promotion["configuration"]["scorer_config"]["evaluation_mode"] == "private"
    assert search["credential_env"] == {"api_key": "OPENAI_API_KEY"}
    assert search["configuration"]["benchmark_config"]["problem_ids"] == ["ahc027", "ahc026"]
    assert search["imports"] == ("alphadiana.benchmarks.ale.ale_bench",)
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


def test_hle_scorer_endpoint_rejects_embedded_credentials() -> None:
    config = resolved_none_config()
    config["benchmark"] = {
        "name": "hle_verified",
        "config": {"max_tasks": 4},
        "scorer_config": {
            "judge_model": "judge",
            "api_base": "https://user:secret@example.test/v1",
        },
    }
    with pytest.raises(SpecificationError, match="userinfo"):
        _envelope_kwargs(load_spec(config), "promotion", credentials=True)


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
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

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
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    config = resolved_none_config()
    diagnosis = {"provider": "openai", "model": "diagnosis-fixture"}
    config["algorithm"] = {"name": "gepa", "optimizer": {"steps": 2, "diagnosis": diagnosis}}
    config["proposer"] = {"model": "gpt-5.6", "api_base": BASE}
    spec = load_spec(config)
    optimize_config = _optimize_config(spec)
    assert optimize_config["method"] == "gepa"
    assert optimize_config["artifact"] == {"kind": "configuration", "agent": _agent_material(spec)}
    assert optimize_config["optimizer"]["reflection"]["model"] == "gpt-5.6"
    assert optimize_config["optimizer"]["diagnosis"] == diagnosis
    assert _envelopes(optimize_config) == [
        EvaluationEnvelope(**optimize_config["search"]),
        EvaluationEnvelope(**optimize_config["promotion"]),
    ]


def test_optimize_config_rejects_proposer_userinfo() -> None:
    config = resolved_none_config()
    config["algorithm"] = {"name": "gepa", "optimizer": {"steps": 1}}
    config["proposer"] = {
        "model": "gpt-5.6",
        "api_base": "https://user:secret@example.test/v1",
    }
    with pytest.raises(SpecificationError, match="userinfo"):
        _optimize_config(load_spec(config))


def test_optimize_config_rejects_reflection_override_userinfo() -> None:
    config = resolved_none_config()
    config["algorithm"] = {
        "name": "gepa",
        "optimizer": {
            "steps": 1,
            "reflection": {"base_url": "https://user:secret@example.test/v1"},
        },
    }
    config["proposer"] = {"model": "gpt-5.6", "api_base": BASE}
    with pytest.raises(SpecificationError, match="userinfo"):
        _optimize_config(load_spec(config))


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
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    revision = subprocess.check_output(
        ["git", "-C", str(extension_repository), "rev-parse", "HEAD"], text=True
    ).strip()
    optimize_config = _optimize_config(load_spec(_meta_config(extension_repository)))
    assert optimize_config["artifact"]["revision"] == revision
    assert optimize_config["optimizer"]["proposer"]["timeout_seconds"] == 600.0
    _envelopes(optimize_config)


def test_meta_harness_selects_structured_chat_without_codex_workspace(
    extension_repository: Path,
) -> None:
    config = _meta_config(extension_repository)
    config["algorithm"]["optimizer"]["proposer"] = {
        "kind": "structured_chat",
        "max_tokens": 4096,
    }
    options = _optimize_config(load_spec(config))["optimizer"]["proposer"]
    assert options["kind"] == "structured_chat"
    assert options["max_tokens"] == 4096
    assert options["base_url"] == BASE
    assert "auth_file" not in options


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
    import alphahebe.backends.verl.runtime.jobs as jobs
    import alphahebe.integrations.diana.models.evaluation as model_evaluation
    import alphahebe.optimization.lifecycle.model as control_model
    import alphahebe.workflows.baselines.runner as runner_module
    from alphahebe.artifacts.model import ModelCheckpoint
    from alphahebe.integrations.diana.models.config import ModelHarnessConfig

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
        "alphahebe.integrations.bindings.huggingface.capture_checkpoint", lambda path: checkpoint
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
                    reason="higher_promotion_score",
                    incumbent_execution_id="incumbent",
                    candidate_execution_id="candidate",
                ),
                incumbent_score=0.2,
                candidate_score=0.8,
            )

    monkeypatch.setattr(model_evaluation, "DianaModelEvaluator", StubEvaluator)
    monkeypatch.setattr(jobs, "VerlTrainingBackend", StubTrainer)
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
        assert experiment["result"]["metrics"] == {
            "incumbent_score": 0.2,
            "candidate_score": 0.8,
            "selected_score": 0.8,
        }
        # Stub controller writes no executions; unknown costs stay null.
        assert experiment["result"]["costs"] == {
            "training": None,
            "incumbent_evaluation": None,
            "candidate_evaluation": None,
        }
        assert wiring["request"].algorithm == algorithm
        assert wiring["request"].checkpoint.policy == checkpoint.policy
        assert experiment["result"]["algorithm"] == algorithm
        assert (output / "summary.json").is_file()
        assert (output / "experiment.json").is_file()


def test_evaluation_arm_records_history_and_report(tmp_path, monkeypatch) -> None:
    import alphahebe.workflows.baselines.runner as runner_module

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
                rewards=(0.75, 0.75),
                successes=(False, True),
                cost=ExecutionCost(prompt_tokens=10, completion_tokens=5, wall_seconds=1.0),
            )

    monkeypatch.setattr(runner_module, "DianaExecutor", StubExecutor)
    spec = load_spec(resolved_none_config())
    experiment = run_baseline(spec, tmp_path / "run")
    assert executed["candidate_id"] == "baseline"
    assert experiment["result"]["score"] == 0.75
    assert experiment["result"]["task_count"] == len(
        load_spec(resolved_none_config()).benchmark.config["problem_ids"]
    )
    assert experiment["result"]["samples_per_task"] == 1
    assert experiment["result"]["successful_samples"] == 1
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
    import alphahebe.backends.verl.runtime.jobs as jobs
    import alphahebe.integrations.diana.models.evaluation as model_evaluation
    import alphahebe.optimization.lifecycle.model as control_model
    import alphahebe.workflows.baselines.runner as runner_module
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
        "alphahebe.integrations.bindings.huggingface.capture_checkpoint", lambda path: checkpoint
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
                incumbent_score=0.2,
                candidate_score=0.8,
            )

    monkeypatch.setattr(model_evaluation, "DianaModelEvaluator", StubEvaluator)
    monkeypatch.setattr(jobs, "VerlTrainingBackend", StubTrainer)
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
    assert experiment["result"]["metrics"] == {
        "incumbent_score": 0.2,
        "candidate_score": 0.8,
        "selected_score": 0.2,
    }


def test_evaluation_arm_counts_tasks_separately_from_samples(tmp_path, monkeypatch) -> None:
    """Two tasks sampled three times each is task_count 2, never 6."""
    import alphahebe.workflows.baselines.runner as runner_module

    class MultiSampleExecutor:
        def __init__(self, root, envelope):
            self.root = Path(root)
            self.envelope = envelope
            self.identity = {"executor": "stub"}

        def execute(self, payload, *, candidate_id):
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=hashlib.sha256(payload.content).hexdigest(),
                score=0.5,
                rewards=(0.5,) * 6,
                successes=(True,) * 6,
                cost=ExecutionCost(wall_seconds=1.0),
            )

    monkeypatch.setattr(runner_module, "DianaExecutor", MultiSampleExecutor)
    config = resolved_none_config()
    config["benchmark"]["num_samples"] = 3
    spec = load_spec(config)
    assert spec.benchmark.num_samples == 3
    assert len(spec.benchmark.config["problem_ids"]) == 2
    experiment = run_baseline(spec, tmp_path / "run")
    assert experiment["result"]["task_count"] == 2
    assert experiment["result"]["samples_per_task"] == 3
    assert experiment["result"]["successful_samples"] == 6


def test_task_caps_that_truncate_frozen_splits_fail_before_training(tmp_path, monkeypatch) -> None:
    """A max_tasks cap below the frozen split inventory is rejected loudly."""
    import alphahebe.backends.verl.runtime.jobs as jobs
    import alphahebe.integrations.diana.models.evaluation as model_evaluation

    constructions = {"trainer": 0}

    class NoTrainer:
        def __init__(self, *args, **kwargs):
            constructions["trainer"] += 1
            raise AssertionError("training must never start under a truncated cap")

    monkeypatch.setattr(model_evaluation, "DianaModelEvaluator", NoTrainer)
    monkeypatch.setattr(jobs, "VerlTrainingBackend", NoTrainer)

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
    monkeypatch.setattr(
        "alphahebe.integrations.bindings.huggingface.capture_checkpoint", lambda path: checkpoint
    )
    config = ale_model_arm("sft", checkpoint=checkpoint_directory)
    config["benchmark"]["config"]["problem_ids"] = ["ahc027", "ahc026", "ahc025"]
    config["benchmark"]["train_problem_ids"] = ["ahc027"]
    config["benchmark"]["heldout_problem_ids"] = ["ahc026", "ahc025"]
    config["benchmark"]["config"]["max_tasks"] = 1
    spec = load_spec(config)
    # train [ahc027] fits the cap of 1, but the frozen held-out split
    # [ahc026, ahc025] does not: the envelope build must reject it before
    # any trainer or evaluator is constructed.
    with pytest.raises(SpecificationError, match="would truncate the frozen"):
        run_baseline(spec, tmp_path / "run")
    assert constructions["trainer"] == 0

    # A cap that covers every frozen authority inventory stays valid.
    config["benchmark"]["config"]["max_tasks"] = 2
    from alphahebe.workflows.baselines.runner import _benchmark_config

    for authority in ("training", "promotion"):
        built = _benchmark_config(load_spec(config), authority)
        assert built["max_tasks"] == 2


def test_execution_cost_preserves_missing_records_as_null() -> None:
    from alphahebe.workflows.baselines.runner import _execution_cost

    class FakeRepository:
        def __init__(self, records):
            self.records = records

        def get_execution(self, execution_id):
            record = self.records.get(execution_id)
            if record is None:
                from alphahebe.runs import RepositoryError

                raise RepositoryError("no such execution")
            return record

    from types import SimpleNamespace

    measured = SimpleNamespace(cost={"wall_seconds": 12.5})
    repository = FakeRepository({"present": measured})
    assert _execution_cost(repository, "present") == {"wall_seconds": 12.5}
    assert _execution_cost(repository, "absent") is None
    repository_empty = FakeRepository({"hollow": SimpleNamespace(cost={})})
    assert _execution_cost(repository_empty, "hollow") is None


def test_evaluation_arm_handles_the_protected_hle_audit(tmp_path, monkeypatch) -> None:
    """HLE-Verified has no task-id mapping by design; the report still lands
    after the paid audit instead of crashing at coverage derivation."""
    import alphahebe.workflows.baselines.runner as runner_module

    class HleStubExecutor:
        def __init__(self, root, envelope):
            self.root = Path(root)
            self.envelope = envelope
            self.identity = {"executor": "stub"}

        def execute(self, payload, *, candidate_id):
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=hashlib.sha256(payload.content).hexdigest(),
                score=0.6,
                rewards=(0.6,) * 4,
                successes=(True, True, False, False),
                cost=ExecutionCost(wall_seconds=2.0),
            )

    monkeypatch.setattr(runner_module, "DianaExecutor", HleStubExecutor)
    config = resolved_none_config()
    config["benchmark"] = {"name": "hle_verified", "config": {"max_tasks": 100}}
    config["benchmark"]["num_samples"] = 2
    spec = load_spec(config)
    experiment = run_baseline(spec, tmp_path / "run")
    assert experiment["result"]["task_count"] == 2
    assert experiment["result"]["samples_per_task"] == 2
    assert experiment["result"]["successful_samples"] == 2
    assert (tmp_path / "run" / "summary.json").is_file()


def test_task_cap_guard_covers_plugin_coerced_values(tmp_path) -> None:
    """Quoted/float caps truncate on the worker; the guard coerces like the
    plugins instead of letting the cap bypass the inventory check."""
    from alphahebe.workflows.baselines.runner import _benchmark_config

    config = ale_model_arm("sft", checkpoint=tmp_path)
    config["benchmark"]["config"]["problem_ids"] = ["ahc027", "ahc026", "ahc025"]
    config["benchmark"]["train_problem_ids"] = ["ahc027"]
    config["benchmark"]["heldout_problem_ids"] = ["ahc026", "ahc025"]
    for bad in ("1", 1.0):
        config["benchmark"]["config"]["max_tasks"] = bad
        with pytest.raises(SpecificationError, match="would truncate the frozen"):
            _benchmark_config(load_spec(config), "promotion")
    config["benchmark"]["config"]["max_tasks"] = True
    with pytest.raises(SpecificationError, match="not a boolean"):
        _benchmark_config(load_spec(config), "promotion")
    config["benchmark"]["config"]["max_tasks"] = "3"
    built = _benchmark_config(load_spec(config), "promotion")
    assert built["max_tasks"] == "3"
