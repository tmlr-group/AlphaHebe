"""Constructed phase ports exercise state/authority; GPU smoke proves training."""

import hashlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from alphahebe.artifacts.model import CheckpointFile, ModelCheckpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.training.self_hpo import DianaHarnessSampler
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelTrainingRequest,
    ModelTrainingResult,
    TrainingCheckpoint,
)
from alphahebe.optimization.methods.model.self_hpo import (
    HardTaskHistory,
    HarnessEvaluationError,
    HarnessProposal,
    SelfHPOOptimizer,
    SelfHPORunner,
    read_training_batches,
)
from alphahebe.runs import RepositoryError, RunRepository


@pytest.fixture
def binding(tmp_path):
    root = tmp_path / "baseline"
    root.mkdir()
    for name, content in (("weights.bin", "fixture"), ("tokenizer.json", "{}"), ("template", "x")):
        (root / name).write_text(content)
    checkpoint = ModelCheckpoint.capture(
        root,
        format="constructed",
        tokenizer_files=("tokenizer.json",),
        template_files=("template",),
    )
    plan = SamplingPlan("initial", checkpoint.policy, ("train-1", "train-2"), 2, 4, 1.0, 17)
    return SelfHPOOptimizer(
        ModelTrainingRequest("grpo", checkpoint, plan, 1, 1e-4, 1, 64),
        ModelHarnessConfig("fixture", config={"system_prompt": "choose", "fixed": 1}),
        ("train-1",),
        ("system_prompt",),
        ("validation",),
        ("test",),
    )


def batch(plan, reward=0.0, success=False):
    turn = TokenTurn((1,), (2,), (1,), (-0.5,))
    return TrainingBatch(
        plan,
        tuple(
            TrainingSample(plan.round_id, task, index, plan.policy, (turn,), reward, success)
            for task in plan.task_ids
            for index in range(plan.group_size)
        ),
    )


class Proposer:
    public_identity = {"fixture": "proposer"}

    def propose(self, checkpoint, parent, fields, feedback):
        self.observed = (checkpoint.policy, fields, feedback)
        return HarnessProposal(
            checkpoint.policy,
            parent,
            {"system_prompt": fields["system_prompt"] + "!"},
            "constructed://proposal",
        )


class Sampler:
    public_identity = {"fixture": "sampler"}

    def sample(self, checkpoint, harness, plan):
        assert checkpoint.policy == plan.policy
        return batch(plan, float(harness.config["system_prompt"].count("!")))


class Trainer:
    def __init__(self, root, harness, *, fail=False):
        self.root, self.harness, self.fail = root, harness, fail
        self.public_identity = {
            "fixture": "trainer",
            "interface": "alphahebe.training-job.v2",
            "training": {"fixture": "training-envelope"},
            "harness_digest": harness.digest,
        }
        self.calls = []

    def train(self, request, *, job_id):
        self.calls.append(request)
        if self.fail:
            raise RuntimeError("constructed trainer failure")
        output = self.root / job_id
        output.mkdir(parents=True)
        parent = request.checkpoint
        checkpoints, summaries, retained, digests = [], [], [], []

        def retain(name, value):
            content = json.dumps(value).encode()
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            retained.append(CheckpointFile(name, len(content), digest))
            return digest

        for step in range(1, request.total_steps + 1):
            model = output / f"model-{step}"
            shutil.copytree(parent.directory, model)
            with (model / "weights.bin").open("a") as target:
                target.write("next")
            checkpoint = ModelCheckpoint.capture(
                model,
                format="constructed",
                tokenizer_files=("tokenizer.json",),
                template_files=("template",),
            )
            plan = replace(
                request.sampling,
                round_id=f"{request.sampling.round_id}-{step}",
                policy=parent.policy,
            )
            prefix = f"native/sampling/step-{step}"
            digests.append(retain(f"{prefix}/batch.json", batch(plan).to_dict()))
            summary = {
                "step": step,
                "policy": asdict(parent.policy),
                "batch_sha256": digests[-1],
            }
            retain(f"{prefix}/identity.json", summary)
            summaries.append(summary)
            checkpoints.append(TrainingCheckpoint(step, checkpoint))
            parent = checkpoint
        retain(
            "native/result.json",
            {
                "status": "complete",
                "algorithm": "grpo",
                "completed_steps": request.total_steps,
                "parent_policy": asdict(request.checkpoint.policy),
                "rounds": summaries,
            },
        )
        provenance = {
            "training_identity": self.public_identity["training"],
            "harness_digest": self.harness.digest,
            "training_data_digests": digests,
        }
        receipt = output / "receipt.json"
        receipt.write_text(
            json.dumps(
                {
                    "schema": "alphahebe.training-receipt.v2",
                    "status": "complete",
                    "request_digest": request.digest,
                    "checkpoints": [asdict(item) for item in checkpoints],
                    "retained_files": [asdict(item) for item in retained],
                    **provenance,
                }
            )
        )
        return ModelTrainingResult(
            request.digest,
            tuple(checkpoints),
            str(receipt),
            hashlib.sha256(receipt.read_bytes()).hexdigest(),
            provenance,
            tuple(retained),
        )


def test_h_step_uses_fixed_policy_and_only_public_search_feedback(binding):
    proposer = Proposer()
    result = binding.h_step(proposer, Sampler())
    assert result.selected.config["system_prompt"] == "choose!"
    assert result.selected.config["fixed"] == 1
    assert result.baseline.plan == result.proposed.plan
    assert proposer.observed == (
        binding.request.checkpoint.policy,
        {"system_prompt": "choose"},
        {"train-1": 0.0},
    )
    assert binding.harness.config["system_prompt"] == "choose"


def test_h_step_tie_retains_parent(binding):
    sampler = Sampler()
    sampler.sample = lambda checkpoint, harness, plan: batch(plan)
    assert binding.h_step(Proposer(), sampler).selected == binding.harness


def test_terminal_candidate_rejection_keeps_parent_and_unknown_score(binding, tmp_path):
    sampler = Sampler()

    def sample(checkpoint, harness, plan):
        if harness != binding.harness:
            raise HarnessEvaluationError("terminal unscored result retained at fixture://result")
        return batch(plan)

    sampler.sample = sample
    selection = binding.h_step(Proposer(), sampler)
    assert selection.selected == binding.harness
    assert selection.scores == (0.0, None)
    assert selection.proposed is None
    repository = RunRepository(tmp_path / "history")
    result = SelfHPORunner(repository).run(
        "rejected",
        binding,
        rounds=1,
        proposer=Proposer(),
        sampler=sampler,
        trainer_factory=lambda harness: Trainer(tmp_path / "jobs", harness),
    )
    assert result["completed_rounds"] == 1
    h_state = next(
        v for v in repository.list_versions("rejected") if v.mutation["phase"] == "round-1-h"
    )
    saved = json.loads(repository.load_payload(h_state.version_id).content)
    assert saved["candidate_evaluation"] == "rejected"
    assert saved["candidate_batch"] is None
    assert saved["scores"] == [0.0, None]


@pytest.mark.parametrize("drift", [False, True])
def test_uncertain_candidate_or_port_drift_remains_fatal(binding, drift):
    sampler = Sampler()

    def sample(checkpoint, harness, plan):
        if harness == binding.harness:
            return batch(plan)
        if drift:
            sampler.public_identity = {"changed": True}
            raise HarnessEvaluationError("terminal failure")
        raise RuntimeError("uncertain execution or cleanup failure")

    sampler.sample = sample
    with pytest.raises((RuntimeError, ValueError), match="identity changed|uncertain execution"):
        binding.h_step(Proposer(), sampler)


def test_unchanged_harness_reuses_measured_parent_without_repeat_dispatch(binding):
    proposer = Proposer()
    proposer.propose = lambda checkpoint, parent, fields, feedback: HarnessProposal(
        checkpoint.policy, parent, fields, "constructed-no-change"
    )
    sampler = Sampler()
    calls = []

    def sample(checkpoint, harness, plan):
        calls.append(harness.digest)
        return batch(plan)

    sampler.sample = sample
    result = binding.h_step(proposer, sampler)
    assert result.selected == binding.harness
    assert result.baseline is result.proposed
    assert calls == [binding.harness.digest]


@pytest.mark.parametrize("changes", [{"fixed": 2}, {"new_key": "x"}])
def test_proposer_cannot_escape_mutation_allowlist(binding, changes):
    proposer = Proposer()
    proposer.propose = lambda checkpoint, parent, fields, feedback: HarnessProposal(
        checkpoint.policy, parent, changes, "fixture"
    )
    with pytest.raises(ValueError, match="allowlist"):
        binding.h_step(proposer, Sampler())


def test_stale_proposal_and_sampler_are_rejected(binding):
    proposer = Proposer()
    proposer.propose = lambda checkpoint, parent, fields, feedback: HarnessProposal(
        checkpoint.policy, "foreign", fields, "fixture"
    )
    with pytest.raises(ValueError, match="foreign"):
        binding.h_step(proposer, Sampler())
    sampler = Sampler()
    sampler.sample = lambda checkpoint, harness, plan: batch(replace(plan, temperature=0.5))
    with pytest.raises(ValueError, match="foreign sampling"):
        binding.h_step(Proposer(), sampler)


def test_port_drift_during_h_step_fails(binding):
    sampler = Sampler()

    def drift(checkpoint, harness, plan):
        sampler.public_identity = {"changed": True}
        return batch(plan)

    sampler.sample = drift
    with pytest.raises(ValueError, match="identity changed"):
        binding.h_step(Proposer(), sampler)


def test_p_step_rejects_foreign_trainer_before_dispatch(binding, tmp_path):
    selected = binding.h_step(Proposer(), Sampler())
    trainer = Trainer(tmp_path / "jobs", binding.harness)
    with pytest.raises(ValueError, match="selected harness"):
        binding.p_step(selected, trainer, job_id="job")
    assert not trainer.calls


def test_hard_tasks_keep_ever_successful_tasks_out(binding):
    plan = binding.request.sampling
    history = HardTaskHistory().observe((batch(plan),), plan.task_ids)
    assert history.hard_tasks == plan.task_ids
    history = history.observe((batch(plan, success=True), batch(plan)), plan.task_ids)
    assert not history.hard_tasks
    unknown = HardTaskHistory().observe((batch(plan, success=None),), plan.task_ids)
    assert not unknown.hard_tasks and unknown.unknown == plan.task_ids
    with pytest.raises(ValueError, match="authorized training"):
        history.observe((batch(replace(plan, task_ids=("test",))),), plan.task_ids)


def test_two_rounds_publish_policy_harness_and_actual_training_hard_tasks(binding, tmp_path):
    repository = RunRepository(tmp_path / "history")
    trainers = []

    def factory(harness):
        trainer = Trainer(tmp_path / "jobs", harness)
        trainers.append(trainer)
        return trainer

    result = SelfHPORunner(repository).run(
        "smoke",
        binding,
        rounds=2,
        proposer=Proposer(),
        sampler=Sampler(),
        trainer_factory=factory,
    )
    assert result["completed_rounds"] == 2
    first, second = result["rounds"]
    assert first["next_search_task_ids"] == ["train-1", "train-2"]
    assert second["parent_policy"] != first["parent_policy"]
    assert trainers[1].calls[0].checkpoint.policy != binding.request.checkpoint.policy
    assert first["harness_digest"] != second["harness_digest"]
    assert len(repository.list_versions("smoke")) == 5
    assert [e.status for e in repository.list_executions("smoke")] == ["complete"] * 4
    reopened = RunRepository(repository.root)
    state = json.loads(reopened.load_payload(result["final_state_version_id"]).content)
    assert state["history"]["succeeded"] == []
    with pytest.raises(RepositoryError, match="already reserved"):
        SelfHPORunner(reopened).run(
            "smoke",
            binding,
            rounds=2,
            proposer=Proposer(),
            sampler=Sampler(),
            trainer_factory=factory,
        )
    assert len(trainers) == 2


def test_failed_p_step_is_durable_and_does_not_advance_round(binding, tmp_path):
    repository = RunRepository(tmp_path / "history")
    with pytest.raises(RuntimeError, match="constructed trainer"):
        SelfHPORunner(repository).run(
            "failure",
            binding,
            rounds=2,
            proposer=Proposer(),
            sampler=Sampler(),
            trainer_factory=lambda harness: Trainer(tmp_path / "jobs", harness, fail=True),
        )
    assert [e.status for e in repository.list_executions("failure")] == ["complete", "failed"]
    assert len(repository.list_versions("failure")) == 2


def test_public_trainer_needs_no_extra_method_and_retains_every_step(binding, tmp_path):
    request = replace(binding.request, total_steps=2)
    trainer = Trainer(tmp_path / "jobs", binding.harness)
    assert not hasattr(trainer, "training_batches")
    result = trainer.train(request, job_id="multi-step")
    batches = read_training_batches(request, result, trainer_identity=trainer.public_identity)
    assert len(batches) == 2
    assert batches[0].plan.policy == request.checkpoint.policy
    assert batches[1].plan.policy == result.checkpoints[0].checkpoint.policy
    assert batches[0].plan.round_id != batches[1].plan.round_id


def test_modified_retained_batch_is_rejected(binding, tmp_path):
    trainer = Trainer(tmp_path / "jobs", binding.harness)
    result = trainer.train(binding.request, job_id="tampered")
    path = Path(result.receipt_path).parent / "native/sampling/step-1/batch.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="differs from its receipt"):
        read_training_batches(binding.request, result, trainer_identity=trainer.public_identity)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("interface", "unsupported"),
        ("training", {"fixture": "another-envelope"}),
        ("harness_digest", "foreign-harness"),
    ],
)
def test_foreign_training_identity_is_rejected(binding, tmp_path, key, value):
    trainer = Trainer(tmp_path / "jobs", binding.harness)
    result = trainer.train(binding.request, job_id="foreign")
    identity = {**trainer.public_identity, key: value}
    with pytest.raises(ValueError, match="evidence contract|different envelope/harness"):
        read_training_batches(binding.request, result, trainer_identity=identity)


def test_receipt_cannot_drop_published_evidence(binding, tmp_path):
    trainer = Trainer(tmp_path / "jobs", binding.harness)
    result = trainer.train(binding.request, job_id="dropped")
    path = Path(result.receipt_path)
    receipt = json.loads(path.read_bytes())
    receipt["retained_files"].pop()
    path.write_text(json.dumps(receipt))
    result = replace(result, receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="differs from its published result"):
        read_training_batches(binding.request, result, trainer_identity=trainer.public_identity)


def test_authenticated_batch_from_different_plan_is_rejected(binding, tmp_path):
    trainer = Trainer(tmp_path / "jobs", binding.harness)
    result = trainer.train(binding.request, job_id="wrong-plan")
    path = Path(result.receipt_path)
    batch_path = path.parent / "native/sampling/step-1/batch.json"
    captured = TrainingBatch.from_dict(json.loads(batch_path.read_bytes()))
    captured = batch(replace(captured.plan, temperature=0.5))
    content = json.dumps(captured.to_dict()).encode()
    batch_path.write_bytes(content)
    files = tuple(
        CheckpointFile(item.path, len(content), hashlib.sha256(content).hexdigest())
        if item.path == "native/sampling/step-1/batch.json"
        else item
        for item in result.retained_files
    )
    receipt = json.loads(path.read_bytes())
    receipt["retained_files"] = [asdict(item) for item in files]
    path.write_text(json.dumps(receipt))
    result = replace(
        result,
        retained_files=files,
        receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with pytest.raises(ValueError, match="trained policy/tasks/sampling plan"):
        read_training_batches(binding.request, result, trainer_identity=trainer.public_identity)


def test_public_sampler_preserves_upstream_opencode_grpo_rejection(binding, tmp_path):
    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope

    envelope = EvaluationEnvelope({"benchmark_name": "fixture", "scorer_name": "fixture"})
    sampler = DianaHarnessSampler(tmp_path, envelope, "cpu")
    harness = ModelHarnessConfig("hebe_opencode", config={"system_prompt": "choose"})
    with pytest.raises(ValueError, match="SFT-only, not a GRPO rollout backend"):
        sampler.sample(binding.request.checkpoint, harness, binding.request.sampling)
    assert list(tmp_path.iterdir()) == [tmp_path / "baseline"]


def test_public_sampler_rejects_foreign_policy_before_dispatch(binding, tmp_path):
    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope

    envelope = EvaluationEnvelope({"benchmark_name": "fixture", "scorer_name": "fixture"})
    sampler = DianaHarnessSampler(tmp_path / "sampling", envelope, "cpu")
    checkpoint = replace(binding.request.checkpoint, directory=str(tmp_path / "foreign"))
    plan = replace(
        binding.request.sampling, policy=replace(checkpoint.policy, weights_digest="a" * 64)
    )
    with pytest.raises(ValueError, match="differs from the requested policy"):
        sampler.sample(checkpoint, binding.harness, plan)
    assert not (tmp_path / "sampling").exists()
