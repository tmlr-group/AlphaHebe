"""Baseline runner resolution, envelope construction and arm dispatch."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from alphahebe.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.experiments import config as config_module
from alphahebe.experiments import load_spec
from alphahebe.experiments.runner import (
    _agent_material,
    _envelope_kwargs,
    _optimize_config,
    run_baseline,
)
from alphahebe.integrations.diana.execution import EvaluationEnvelope

IMAGE = "sha256:" + "0" * 64
BASE = "http://127.0.0.1:8000/v1"

ALE_NONE = {
    "schema": "alphahebe.baseline-experiment.v1",
    "harness": {
        "name": "pi",
        "image": IMAGE,
        "config": {"timeout": 60, "system_prompt": "Solve."},
    },
    "model": {"name": "Qwen/Qwen3.6-35B-A3B", "api_base": BASE},
    "benchmark": {
        "name": "ale_bench",
        "config": {
            "lite_version": True,
            "problem_ids": ["ahc027"],
            "code_language": "cpp20",
        },
        "timeout_seconds": 600,
    },
    "algorithm": {"name": "none"},
}


def test_agent_material_requires_resolved_inputs(monkeypatch) -> None:
    spec = load_spec(ALE_NONE)
    material = _agent_material(spec)
    assert material == {
        "name": "pi",
        "version": "model-deployment-v1",
        "config": {
            "image": IMAGE,
            "model": "Qwen/Qwen3.6-35B-A3B",
            "api_base": BASE,
            "timeout": 60,
            "system_prompt": "Solve.",
        },
    }
    without_image = json.loads(json.dumps(ALE_NONE))
    without_image["harness"]["image"] = None
    spec = load_spec(without_image)
    with pytest.raises(config_module.SpecificationError, match="PI_HARNESS_IMAGE"):
        _agent_material(spec)
    bad = json.loads(json.dumps(ALE_NONE))
    bad["harness"]["image"] = "localhost/diana-native:1"
    with pytest.raises(config_module.SpecificationError, match="sha256"):
        _agent_material(load_spec(bad))


def test_envelope_kwargs_split_ale_bench_by_seed_authority() -> None:
    spec = load_spec(ALE_NONE)
    search = _envelope_kwargs(spec, "search", credentials=True)
    promotion = _envelope_kwargs(spec, "promotion", credentials=True)
    assert search["configuration"]["scorer_config"]["evaluation_mode"] == "public"
    assert promotion["configuration"]["scorer_config"]["evaluation_mode"] == "private"
    assert search["credential_env"] == {"api_key": "OPENAI_API_KEY"}
    assert search["configuration"]["benchmark_config"]["problem_ids"] == ["ahc027"]
    assert search["imports"] == ("alphahebe.integrations.diana.benchmarks.ale_bench",)
    local = _envelope_kwargs(spec, "training", credentials=False)
    assert "credential_env" not in local


def test_envelope_kwargs_route_hle_judge_credentials() -> None:
    config = {
        **ALE_NONE,
        "benchmark": {
            "name": "hle_verified",
            "config": {"max_tasks": 4},
            "scorer_config": {"judge_model": "gpt-5-mini"},
        },
        "proposer": {"model": "gpt-5-mini", "api_key_env": "JUDGE_API_KEY"},
    }
    kwargs = _envelope_kwargs(load_spec(config), "promotion", credentials=True)
    assert kwargs["scorer_credential_env"] == {"api_key": "JUDGE_API_KEY"}
    assert "credential_env" not in kwargs


def test_optimize_config_gepa_satisfies_the_frozen_split_contract() -> None:
    from alphahebe.integrations.diana.optimize import _envelopes

    config = {
        **ALE_NONE,
        "algorithm": {"name": "gepa", "optimizer": {"steps": 2}},
        "proposer": {"model": "gpt-5.6", "api_base": BASE},
    }
    optimize_config = _optimize_config(load_spec(config))
    assert optimize_config["method"] == "gepa"
    assert optimize_config["artifact"] == {
        "kind": "configuration",
        "agent": _agent_material(load_spec(config)),
    }
    assert optimize_config["optimizer"]["reflection"]["model"] == "gpt-5.6"
    assert _envelopes(optimize_config) == [
        EvaluationEnvelope(**optimize_config["search"]),
        EvaluationEnvelope(**optimize_config["promotion"]),
    ]


def test_optimize_config_meta_harness_pins_the_tracked_revision(tmp_path) -> None:
    from alphahebe.integrations.diana.optimize import _envelopes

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
    revision = subprocess.check_output(
        ["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True
    ).strip()
    config = {
        **ALE_NONE,
        "harness": {
            **ALE_NONE["harness"],
            "source": {"workspace": str(workspace), "entrypoint": "candidate.ts"},
        },
        "algorithm": {"name": "meta_harness", "optimizer": {"objective": "Improve."}},
        "proposer": {"model": "gpt-5.6", "api_base": BASE},
    }
    optimize_config = _optimize_config(load_spec(config))
    assert optimize_config["artifact"]["revision"] == revision
    assert optimize_config["optimizer"]["proposer"]["timeout_seconds"] == 600.0
    _envelopes(optimize_config)
    (workspace / "extra.ts").write_text("export {};\n")
    subprocess.run(["git", "-C", str(workspace), "add", "extra.ts"], check=True)
    with pytest.raises(config_module.SpecificationError, match="one tracked source file"):
        _optimize_config(load_spec(config))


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
    spec = load_spec(ALE_NONE)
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
        run_baseline(load_spec(ALE_NONE), output, resume=True)


def test_proposer_endpoint_is_required_for_optimization_arms() -> None:
    config = {
        **ALE_NONE,
        "algorithm": {"name": "gepa", "optimizer": {"steps": 1}},
        "proposer": {"model": "gpt-5.6"},
    }
    with pytest.raises(config_module.SpecificationError, match="proposer endpoint"):
        _optimize_config(load_spec(config))
