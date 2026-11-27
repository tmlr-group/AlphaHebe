"""CLI regression: a rejected resume must preserve the original replay binding."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.harnesses import pi_target
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.runs import IdempotencyConflict, RunRepository


@pytest.mark.parametrize("controlled", [False, True])
def test_ordered_round_config_retains_legacy_default(pi_circle_example, controlled):
    config = pi_circle_example.ordered_search_config(
        SimpleNamespace(iterations=20, controller_termination=controlled), "public-task"
    )
    assert config.train_ids == config.selection_ids == ("public-task",)
    assert config.reflection_minibatch_size == 1
    assert config.max_iterations == (20 if controlled else None)
    assert config.use_merge is not controlled
    assert config.skip_perfect_score is False


@pytest.mark.parametrize("method,classic", [("gepa", False), ("meta-harness", True)])
def test_controller_rounds_rejected_before_execution(pi_circle_example, method, classic):
    with pytest.raises(ValueError, match="--controller-termination requires"):
        pi_circle_example.run(
            SimpleNamespace(
                iterations=20,
                controller_termination=True,
                method=method,
                gepa_classic=classic,
            )
        )


def test_rejected_target_resume_does_not_overwrite_binding(
    tmp_path, monkeypatch, pi_circle_example
):
    private = tmp_path / "private"
    private.mkdir()
    (private / "history-access").write_text("synthetic-history-access")
    binding = private / "target-config.json"
    original = '{"model":"original-model","provider":"synthetic"}\n'
    binding.write_text(original)
    repository = RunRepository(
        tmp_path / "history", protected_access_token="synthetic-history-access"
    )
    repository.create_run("pi-pi-harness-gepa", {"original": True})
    monkeypatch.setattr(
        pi_target,
        "PiTargetDianaExecutor",
        lambda *a, **k: SimpleNamespace(identity={"model": "changed-model"}),
    )
    monkeypatch.setattr(pi_circle_example, "target_execution_context", lambda _: "fixed")
    seed = {
        "name": "hebe_pi_target",
        "version": "1",
        "config": {
            "harness": {
                "schema": "alphahebe.pi-target-harness.v1",
                "system_prompt": "Solve the task.",
                "stages": ["Answer."],
                "submit_description": "Submit an answer.",
            }
        },
    }
    target = PiOptimizerConfig(
        provider="openai-codex", model="changed-model", codex_auth_file=Path("/unused/auth.json")
    )
    with pytest.raises(IdempotencyConflict):
        pi_circle_example._run_locked(
            SimpleNamespace(method="gepa", target="pi-harness", resume=True, iterations=1),
            SimpleNamespace(identity={"model": "synthetic-optimizer"}),
            EvaluationEnvelope({"benchmark_name": "unused", "scorer_name": "unused"}),
            SimpleNamespace(task_id="public-task"),
            seed,
            None,
            tmp_path,
            target=target,
        )
    assert binding.read_text() == original
    assert json.loads(binding.read_text())["model"] == "original-model"
