"""Constructed lifecycle fixtures verify state transitions, not training numerics."""

import hashlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from alphahebe.artifacts.model import CheckpointFile, ModelCheckpoint
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelTrainingRequest,
    ModelTrainingResult,
    TrainingCheckpoint,
    TrainingCost,
)
from alphahebe.optimization.lifecycle.model import ModelOptimizationController
from alphahebe.optimization.methods.model.sft.selection import SFTSelection
from alphahebe.runs import RepositoryError, RunRepository
from alphahebe.runs.history import RunHistory
from alphahebe.runs.models import export_model, load_exported_model, resolve_exported_model
from alphahebe.runs.operations import inspect_run


@pytest.fixture
def training_request(tmp_path):
    root = tmp_path / "baseline"
    root.mkdir()
    for name in ("weights", "tokenizer", "template"):
        (root / name).write_text(name)
    checkpoint = ModelCheckpoint.capture(
        root, format="test", tokenizer_files=("tokenizer",), template_files=("template",)
    )
    return ModelTrainingRequest(
        "sft",
        checkpoint,
        SamplingPlan("train", checkpoint.policy, ("train-task",), 2, 4, 1.0, 0),
        2,
        0.001,
        2,
        64,
        data_selection=SFTSelection("all_valid"),
    )


class ConstructedTrainer:
    public_identity = {"provider": "constructed-test"}

    def __init__(self, root, failure=None):
        self.root = root
        self.failure = failure
        self.calls = 0

    def train(self, training_request, *, job_id):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        destination = self.root / "candidate"
        shutil.copytree(training_request.checkpoint.directory, destination)
        (destination / "weights").write_text("changed fixture")
        checkpoint = ModelCheckpoint.capture(
            destination, format="test", tokenizer_files=("tokenizer",), template_files=("template",)
        )
        receipt = self.root / "receipt.json"
        receipt.write_text(
            json.dumps({"job_id": job_id, "request_digest": training_request.digest})
        )
        return ModelTrainingResult(
            training_request.digest,
            (TrainingCheckpoint(training_request.total_steps, checkpoint),),
            str(receipt),
            hashlib.sha256(receipt.read_bytes()).hexdigest(),
            {"fixture": True},
        )


class ConstructedEvaluator:
    public_identity = {"schema": "constructed-test", "sampling": [1, 2]}
    task_ids = ("heldout-task",)

    def __init__(self, candidate_score=1.0, fail=None):
        self.candidate_score = candidate_score
        self.fail = fail

    def collect(self, version, candidate_id):
        failed = candidate_id == self.fail
        return ExecutionEvidence(
            candidate_id,
            "failed" if failed else "complete",
            artifact_digest=version.artifact_digest,
            evaluator_digest="fixed-test-evaluator",
            score=None if failed else 0.0 if candidate_id == "incumbent" else self.candidate_score,
            error="fixture failure" if failed else None,
        )


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
@pytest.mark.parametrize(
    "cost",
    [TrainingCost(), TrainingCost(101, 17, 3, 0, 2.5)],
)
def test_training_cost_survives_reopen_and_inspection(training_request, tmp_path, algorithm, cost):
    class CostedTrainer(ConstructedTrainer):
        def train(self, request, *, job_id):
            return replace(super().train(request, job_id=job_id), cost=cost)

    request = replace(
        training_request,
        algorithm=algorithm,
        data_selection=training_request.data_selection if algorithm == "sft" else None,
    )
    repository = RunRepository(tmp_path / "history")
    result = ModelOptimizationController(
        repository, CostedTrainer(tmp_path), ConstructedEvaluator()
    ).run("run", request)
    reopened = RunRepository(tmp_path / "history")
    execution = reopened.get_execution(result.training_execution_id)
    assert dict(execution.cost) == asdict(cost)
    report = json.loads(json.dumps(inspect_run(reopened, "run")))
    execution = next(
        item
        for item in report["executions"]
        if item["execution_id"] == result.training_execution_id
    )
    assert execution["cost"] == asdict(cost)
    history = RunHistory(reopened)
    rows = history.inspect("run")["measurements"]
    training, incumbent, candidate = rows
    assert training["execution"]["execution_id"] == result.training_execution_id
    assert training["execution"]["evidence_ref"].startswith("training-receipt://sha256/")
    assert training["execution"]["cost"] == asdict(cost)
    assert training["evidence_state"] == "unavailable" and training["score"] is None
    assert incumbent["evidence_state"] == candidate["evidence_state"] == "protected"
    assert history.performance("run", scope=training["scope_id"])["ranking"] == []


@pytest.mark.parametrize(
    "field", ["prompt_tokens", "completion_tokens", "model_calls", "tool_calls"]
)
@pytest.mark.parametrize("value", [-1, True, 1.5, "1", float("nan")])
def test_training_cost_rejects_invalid_counts(field, value):
    with pytest.raises(ValueError, match=field):
        TrainingCost(**{field: value})


@pytest.mark.parametrize("value", [-1, True, "1", float("nan"), float("inf")])
def test_training_cost_rejects_invalid_duration(value):
    with pytest.raises(ValueError, match="wall_seconds"):
        TrainingCost(wall_seconds=value)


def test_training_cost_roundtrip_preserves_zero_and_unknown():
    cost = TrainingCost(prompt_tokens=0, wall_seconds=0)
    assert TrainingCost(**json.loads(json.dumps(asdict(cost)))) == cost
    assert cost.model_calls is None


@pytest.mark.parametrize(
    "score,outcome", [(1.0, "promoted"), (0.0, "retained"), (-1.0, "retained")]
)
def test_versions_training_and_promotion_are_durable(training_request, tmp_path, score, outcome):
    repository = RunRepository(tmp_path / "history")
    trainer = ConstructedTrainer(tmp_path)
    controller = ModelOptimizationController(repository, trainer, ConstructedEvaluator(score))
    result = controller.run("run", training_request)
    assert result.decision.outcome == outcome
    assert result.incumbent_score == 0.0
    assert result.candidate_score == score
    assert result.training_execution_ids == (result.training_execution_id,)
    assert result.selected_version == (
        result.candidate_versions[-1] if outcome == "promoted" else result.baseline_version
    )
    reopened = RunRepository(tmp_path / "history")
    assert reopened.get_promotion(result.decision.decision_id) == result.decision
    assert len(reopened.list_versions("run")) == 2
    assert result.candidate_versions[0].parent_version_id == result.baseline_version.version_id
    executions = reopened.list_executions("run")
    assert len(executions) == 3 and all(item.status == "complete" for item in executions)
    assert executions[0].envelope["authority"] == "training"
    assert executions[0].reproduction.runtime_resume.state == "blocked"
    assert all(item.protected_evidence_ref is None for item in executions)
    with pytest.raises(RepositoryError, match="already exists"):
        controller.run("run", training_request)
    assert trainer.calls == 1
    json.dumps(inspect_run(reopened, "run"))


@pytest.mark.parametrize(
    "failure,status",
    [(RuntimeError("private error"), "failed"), (KeyboardInterrupt(), "cancelled")],
)
def test_failure_never_promotes_or_replaces_incumbent(training_request, tmp_path, failure, status):
    repository = RunRepository(tmp_path / "history")
    controller = ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path, failure), ConstructedEvaluator()
    )
    with pytest.raises(type(failure)):
        controller.run("run", training_request)
    assert len(repository.list_versions("run")) == 1
    assert not repository.list_promotions("run")
    (execution,) = repository.list_executions("run")
    assert execution.status == status
    assert "private error" not in execution.error
    assert repository.list_attempts("run")[-1].status == "rejected"


def test_candidate_evaluation_failure_records_rejection(training_request, tmp_path):
    repository = RunRepository(tmp_path / "history")
    result = ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path), ConstructedEvaluator(fail="candidate")
    ).run("run", training_request)
    assert result.decision.outcome == "rejected"
    assert result.selected_version == result.baseline_version
    assert result.incumbent_score == 0.0
    assert result.candidate_score is None


def test_protected_task_overlap_fails_before_training(training_request, tmp_path):
    trainer = ConstructedTrainer(tmp_path)
    evaluator = ConstructedEvaluator()
    evaluator.task_ids = training_request.sampling.task_ids
    with pytest.raises(ValueError, match="disjoint"):
        ModelOptimizationController(RunRepository(tmp_path / "history"), trainer, evaluator).run(
            "run", training_request
        )
    assert trainer.calls == 0


def test_model_export_backs_up_weights_and_rejects_tampering(training_request, tmp_path):
    repository = RunRepository(tmp_path / "history")
    result = ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path), ConstructedEvaluator()
    ).run("run", training_request)
    exported = export_model(repository, result.selected_version.version_id, tmp_path / "export")
    model = load_exported_model(exported)
    assert model.directory == str(exported / "checkpoint")
    assert (
        ModelCheckpoint.from_payload(
            repository.load_payload(result.selected_version.version_id)
        ).policy
        == model.policy
    )
    (exported / "checkpoint" / "weights").write_text("corrupted")
    with pytest.raises(ValueError, match="contents differ"):
        load_exported_model(exported)


def test_training_result_admission_does_not_rehash_weights(training_request, tmp_path, monkeypatch):
    def forbid_verification(*args, **kwargs):
        pytest.fail("training result admission must not rehash model weights")

    monkeypatch.setattr(ModelCheckpoint, "verify", forbid_verification)
    repository = RunRepository(tmp_path / "history")
    result = ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path), ConstructedEvaluator()
    ).run("run", training_request)
    assert result.decision.outcome == "promoted"


def test_exported_publication_resolves_without_rehashing(training_request, tmp_path, monkeypatch):
    repository = RunRepository(tmp_path / "history")
    result = ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path), ConstructedEvaluator()
    ).run("run", training_request)
    exported = export_model(repository, result.selected_version.version_id, tmp_path / "export")

    def forbid_verification(*args, **kwargs):
        pytest.fail("exported model admission must not rehash weights")

    monkeypatch.setattr(ModelCheckpoint, "verify", forbid_verification)
    assert resolve_exported_model(exported).directory == str(exported / "checkpoint")


def test_training_request_roundtrip_and_digest(training_request):
    assert ModelTrainingRequest.from_dict(asdict(training_request)) == training_request
    assert replace(training_request, total_steps=3).digest != training_request.digest


def test_inspection_does_not_read_published_weights(training_request, tmp_path, monkeypatch):
    repository = RunRepository(tmp_path / "history")
    ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path), ConstructedEvaluator()
    ).run("run", training_request)
    weights = {
        Path(ModelCheckpoint.from_payload(repository.load_payload(version.version_id)).directory)
        / "weights"
        for version in repository.list_versions("run")
        if version.artifact_kind == "model"
    }
    open_file = Path.open

    def refuse_weight_read(path, mode="r", *args, **kwargs):
        if path in weights and ("r" in mode or "+" in mode):
            pytest.fail("ordinary run inspection must not read published model weights")
        return open_file(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refuse_weight_read)
    for _ in range(2):
        availability = inspect_run(repository, "run")["model_checkpoint_availability"]
        assert len(availability) == len(weights)
        assert all(item["state"] == "available" for item in availability.values())


def test_inspection_detects_missing_external_weights(training_request, tmp_path):
    repository = RunRepository(tmp_path / "history")
    result = ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path), ConstructedEvaluator()
    ).run("run", training_request)
    checkpoint = ModelCheckpoint.from_payload(
        repository.load_payload(result.selected_version.version_id)
    )
    (Path(checkpoint.directory) / "weights").unlink()
    availability = inspect_run(repository, "run")["model_checkpoint_availability"]
    assert availability[result.selected_version.version_id]["state"] == "blocked"
    with pytest.raises(ValueError, match="contents differ"):
        export_model(repository, result.selected_version.version_id, tmp_path / "export")


def test_training_result_revalidates_retained_data(training_request, tmp_path):
    result = ConstructedTrainer(tmp_path).train(training_request, job_id="job")
    data = tmp_path / "batch.json"
    data.write_bytes(b"authorized native tokens")
    record = CheckpointFile(
        "batch.json", data.stat().st_size, hashlib.sha256(data.read_bytes()).hexdigest()
    )
    result = replace(result, retained_files=(record,))
    result.verify(training_request)
    data.write_bytes(b"different tokens")
    with pytest.raises(ValueError, match="retained training file"):
        result.verify(training_request)


def test_training_result_rejects_wrong_request(training_request, tmp_path):
    result = ConstructedTrainer(tmp_path).train(training_request, job_id="job")
    with pytest.raises(ValueError, match="requested job"):
        replace(result, request_digest="incorrect").verify(training_request)


def test_modified_training_receipt_is_rejected(training_request, tmp_path):
    result = ConstructedTrainer(tmp_path).train(training_request, job_id="job")
    from pathlib import Path

    Path(result.receipt_path).write_text("changed")
    with pytest.raises(ValueError, match="receipt no longer"):
        result.verify(training_request)


def test_changing_protected_evaluator_during_training_cannot_promote(training_request, tmp_path):
    repository = RunRepository(tmp_path / "history")
    evaluator = ConstructedEvaluator()

    class ChangingTrainer(ConstructedTrainer):
        def train(self, request, *, job_id):
            result = super().train(request, job_id=job_id)
            evaluator.public_identity = {"schema": "different-evaluator"}
            return result

    with pytest.raises(ValueError, match="evaluator changed"):
        ModelOptimizationController(repository, ChangingTrainer(tmp_path), evaluator).run(
            "run", training_request
        )
    assert not repository.list_promotions("run")


def test_training_binding_cannot_change_mid_job(training_request, tmp_path):
    repository = RunRepository(tmp_path / "history")

    class ChangingTrainer(ConstructedTrainer):
        def train(self, request, *, job_id):
            result = super().train(request, job_id=job_id)
            self.public_identity = {"provider": "different-training-data"}
            return result

    with pytest.raises(ValueError, match="trainer binding changed"):
        ModelOptimizationController(
            repository, ChangingTrainer(tmp_path), ConstructedEvaluator()
        ).run("run", training_request)
    assert len(repository.list_versions("run")) == 1
    assert repository.list_executions("run")[0].status == "failed"


@pytest.mark.parametrize(
    "field,value",
    [
        ("algorithm", "ppo"),
        ("learning_rate", float("nan")),
        ("total_steps", True),
        ("micro_batch_size", 0),
        ("max_prompt_tokens", 0),
    ],
)
def test_invalid_training_request(training_request, field, value):
    with pytest.raises(ValueError):
        replace(training_request, **{field: value})


def test_sft_requires_explicit_selection_and_grpo_rejects_it(training_request):
    with pytest.raises(ValueError, match="explicit data_selection"):
        replace(training_request, data_selection=None)
    with pytest.raises(ValueError, match="GRPO groups"):
        replace(training_request, algorithm="grpo")
    assert replace(training_request, micro_batch_size=3).micro_batch_size == 3
    with pytest.raises(ValueError, match="microbatches"):
        replace(training_request, algorithm="grpo", data_selection=None, micro_batch_size=3)


def test_harness_mismatch_fails_before_creating_run(training_request, tmp_path):
    trainer = ConstructedTrainer(tmp_path)
    trainer.public_identity = {"harness_digest": "a" * 64}
    evaluator = ConstructedEvaluator()
    evaluator.public_identity = {"harness_digest": "b" * 64}
    repository = RunRepository(tmp_path / "history")
    with pytest.raises(ValueError, match="same configured harness"):
        ModelOptimizationController(repository, trainer, evaluator).run("run", training_request)


@pytest.mark.parametrize("cancel_at", ["incumbent", "candidate"])
def test_cancelled_promotion_execution_is_not_left_pending(training_request, tmp_path, cancel_at):
    class CancelledEvaluator(ConstructedEvaluator):
        def collect(self, version, candidate_id):
            if candidate_id == cancel_at:
                raise KeyboardInterrupt("private evaluator diagnostic")
            return super().collect(version, candidate_id)

    repository = RunRepository(tmp_path / "history")
    controller = ModelOptimizationController(
        repository, ConstructedTrainer(tmp_path), CancelledEvaluator()
    )
    with pytest.raises(KeyboardInterrupt):
        controller.run("run", training_request)
    executions = repository.list_executions("run")
    assert executions[0].status == "complete"  # Training finished before cancellation.
    assert executions[-1].status == "cancelled"
    assert all(execution.status != "pending" for execution in executions)
    assert "private evaluator diagnostic" not in executions[-1].error
    assert not repository.list_promotions("run")
