"""Projection/authority unit fixtures; actual checkpoint loading has a separate smoke."""

import hashlib
from dataclasses import asdict, replace

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.diana.models import evaluation as model_evaluation
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.runs import RepositoryError, RunRepository
from alphahebe.runs.history import RunHistory


@pytest.fixture
def evaluator_fixture(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    for name in ("weights", "tokenizer", "template"):
        (root / name).write_text(name)
    checkpoint = ModelCheckpoint.capture(
        root, format="test", tokenizer_files=("tokenizer",), template_files=("template",)
    )
    repository = RunRepository(tmp_path / "history", protected_access_token="fixture-token")
    repository.create_run("run", {})
    attempt = repository.record_attempt(
        run_id="run", method_id="test", status="materialized", idempotency_key="base"
    )
    version = repository.commit_artifact(
        run_id="run",
        attempt_id=attempt.attempt_id,
        payload=checkpoint.to_payload(),
        idempotency_key="base",
    )

    class ConstructedExecutor:
        identity = {"fixture": True}
        wrong_policy = False
        wrong_tasks = False

        def __init__(self, *args, **kwargs):
            pass

        def _run_material(self, payload, material, *, candidate_id):
            self.observed_material = material
            plan = material["config"]["hebe_sampling"]
            capture = {
                "tokens_native": True,
                "policy": asdict(checkpoint.policy) if not self.wrong_policy else {},
                "sampling_plan": plan,
            }
            evidence = ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=hashlib.sha256(payload.content).hexdigest(),
                execution_digest="native-execution",
                evaluator_digest="native-evaluator",
                score=1.0,
            )
            return evidence, {
                "manifest": {
                    "expected_task_ids": [
                        "wrong-task" if self.wrong_tasks else "private-heldout-id"
                    ]
                },
                "records": [{"metadata": {"hebe_training": capture}}],
            }

    monkeypatch.setattr(model_evaluation, "DianaExecutor", ConstructedExecutor)
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [
                    {
                        "id": "private-heldout-id",
                        "problem": "private prompt",
                        "answer": "protected answer",
                    }
                ]
            },
        }
    )
    evaluator = model_evaluation.DianaModelEvaluator(
        repository,
        tmp_path / "evaluation",
        envelope,
        task_ids=("private-heldout-id",),
        max_new_tokens=4,
    )
    return repository, version, evaluator


def test_binding_distinguishes_model_and_harness_artifact(evaluator_fixture):
    _, version, evaluator = evaluator_fixture
    evidence = evaluator.collect(version, "candidate")
    assert evidence.artifact_digest == version.artifact_digest
    assert evidence.execution_digest != "native-execution"
    assert evidence.evaluator_digest != "native-evaluator"
    assert "private-heldout-id" not in str(evaluator.public_identity)
    assert "protected answer" not in str(evaluator.public_identity)


def test_evaluation_does_not_rehash_published_weights(evaluator_fixture, monkeypatch):
    _, version, evaluator = evaluator_fixture

    def forbid_verification(*args, **kwargs):
        pytest.fail("model evaluation must not rehash published weights")

    monkeypatch.setattr(ModelCheckpoint, "verify", forbid_verification)
    assert evaluator.collect(version, "candidate").status == "complete"


def test_foreign_loaded_policy_is_rejected(evaluator_fixture):
    _, version, evaluator = evaluator_fixture
    evaluator.executor.wrong_policy = True
    with pytest.raises(ValueError, match="attest"):
        evaluator.collect(version, "candidate")


def test_configured_harness_is_used_for_model_evaluation(evaluator_fixture):
    from alphahebe.integrations.diana.models.config import ModelHarnessConfig

    repository, version, original = evaluator_fixture
    evaluator = model_evaluation.DianaModelEvaluator(
        repository,
        original.output_root,
        original.envelope,
        task_ids=original.task_ids,
        max_new_tokens=4,
        harness=ModelHarnessConfig("constructed_multi_turn", config={"max_turns": 3}),
    )
    evaluator.collect(version, "candidate")
    material = evaluator.executor.observed_material
    assert material["name"] == "constructed_multi_turn"
    assert material["config"]["max_turns"] == 3
    assert material["config"]["hebe_checkpoint_contract"] == "v1"
    assert evaluator.public_identity["harness_digest"] != original.public_identity["harness_digest"]


def test_wrong_protected_task_set_is_rejected(evaluator_fixture):
    _, version, evaluator = evaluator_fixture
    evaluator.executor.wrong_tasks = True
    with pytest.raises(ValueError, match="task set"):
        evaluator.collect(version, "candidate")


def test_training_execution_cannot_be_replayed_as_protected_evaluation(evaluator_fixture):
    repository, version, evaluator = evaluator_fixture
    original = repository.begin_execution(
        run_id="run",
        artifact_version_id=version.version_id,
        envelope={"authority": "training"},
        idempotency_key="training",
    )
    with pytest.raises(ValueError, match="original protected"):
        evaluator.replay(original.execution_id, idempotency_key="not-allowed")
    assert len(repository.list_executions("run")) == 1


def _record_protected_evaluation(repository, version, evaluator):
    collector = RepositoryEvidenceCollector(
        evaluator,
        repository,
        run_id="run",
        authority="promotion",
        envelope=evaluator.public_identity,
    )
    collector.collect(version, "candidate")
    return repository.get_execution(collector.execution_id_for("candidate"))


@pytest.mark.parametrize("status", ["complete", "failed"])
def test_model_replay_evidence_survives_reopen(evaluator_fixture, monkeypatch, status):
    repository, version, evaluator = evaluator_fixture
    original = _record_protected_evaluation(repository, version, evaluator)
    run_material = evaluator.executor._run_material
    calls = []

    def rerun(*args, **kwargs):
        calls.append(kwargs["candidate_id"])
        evidence, result = run_material(*args, **kwargs)
        return replace(
            evidence,
            status=status,
            score=0.75 if status == "complete" else None,
            error="constructed evaluation failure" if status == "failed" else None,
        ), result

    monkeypatch.setattr(evaluator.executor, "_run_material", rerun)
    evidence = evaluator.replay(original.execution_id, idempotency_key="rerun")
    reopened = RunRepository(repository.root, protected_access_token="fixture-token")
    saved_original, replay = reopened.list_executions("run")
    assert saved_original == original
    assert replay.replay_of_execution_id == original.execution_id
    assert replay.artifact_version_id == original.artifact_version_id
    assert replay.status == status and replay.protected_evidence_ref is None
    with pytest.raises(PermissionError):
        reopened.load_execution_evidence(replay.execution_id, access_token="wrong")
    saved = reopened.load_execution_evidence(replay.execution_id, access_token="fixture-token")
    assert saved["execution_digest"] == evidence.execution_digest
    assert saved["evaluator_digest"] == evidence.evaluator_digest
    assert saved["artifact_digest"] == version.artifact_digest
    assert saved["score"] == evidence.score and saved["error"] == evidence.error
    assert [
        row["score"]
        for row in RunHistory(reopened).measurements("run", access_token="fixture-token")
    ] == [1.0, evidence.score]
    with pytest.raises(RepositoryError, match="replay already exists"):
        evaluator.replay(original.execution_id, idempotency_key="rerun")
    assert calls == ["candidate"]


def test_model_replay_storage_failure_leaves_no_dangling_reference(evaluator_fixture, monkeypatch):
    repository, version, evaluator = evaluator_fixture
    original = _record_protected_evaluation(repository, version, evaluator)

    def unavailable(*args, **kwargs):
        raise OSError("constructed replay evidence storage failure")

    monkeypatch.setattr(repository, "store_execution_evidence", unavailable)
    with pytest.raises(OSError, match="replay evidence storage failure"):
        evaluator.replay(original.execution_id, idempotency_key="rerun")
    reopened = RunRepository(repository.root, protected_access_token="fixture-token")
    _, replay = reopened.list_executions("run")
    protected = reopened.get_protected_execution(replay.execution_id, access_token="fixture-token")
    assert protected.status == "failed" and protected.protected_evidence_ref is None


def test_model_evaluator_binds_the_configured_runtime(tmp_path):
    """The evaluator's executor and public identity record the bound runtime."""
    import json

    from alphahebe.integrations.diana.models.evaluation import DianaModelEvaluator
    from alphahebe.integrations.diana.runtime.execution import DianaExecutor
    from alphahebe.integrations.diana.runtime.provenance import (
        implementation_identity,
        verify_runtime,
    )

    expected = implementation_identity()
    report = json.dumps(
        {
            "runtime": verify_runtime(),
            "implementation": {**expected, "python": "9.9.stub"},
            "plugin_code": {},
        }
    )
    interpreter = tmp_path / "venv-python"
    interpreter.write_text(f"#!/bin/sh\nprintf '%s' {json.dumps(report)}\n")
    interpreter.chmod(0o755)
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {"problems": [{"id": "heldout", "problem": "p", "answer": "a"}]},
        }
    )
    repository = RunRepository(tmp_path / "history")
    evaluator = DianaModelEvaluator(
        repository,
        tmp_path / "evaluation",
        envelope,
        task_ids=("heldout",),
        max_new_tokens=8,
        python=interpreter,
        gpu="3",
        library_path="/opt/model-libs",
    )
    assert isinstance(evaluator.executor, DianaExecutor)
    assert evaluator.executor.python == interpreter.absolute()
    assert evaluator.executor.gpu == "3"
    assert evaluator.executor.library_path == "/opt/model-libs"
    assert evaluator.public_identity["model_runtime"] == {
        "python": str(interpreter),
        "gpu": "3",
        "library_path": "/opt/model-libs",
    }
    assert evaluator.executor.identity["implementation"]["python"] == "9.9.stub"
    assert evaluator.executor.runtime["commit"] == verify_runtime()["commit"]
    assert evaluator.executor.identity["implementation"]["code_digest"] == expected["code_digest"]


def test_search_projection_is_explicit_detached_and_identity_bound(evaluator_fixture, tmp_path):
    repository, version, evaluator = evaluator_fixture
    observed = []

    def project(records):
        observed.append(records)
        return {
            "examples": [
                {
                    "task_id": "private-heldout-id",
                    "public_input": "authorized-fixture",
                    "output": "measured",
                }
            ],
            "evidence_ids": ["authorized/0"],
        }

    search = model_evaluation.DianaModelSearchEvaluator(
        repository,
        tmp_path / "search",
        evaluator.envelope,
        project=project,
        projection_identity={"fixture": "authorized-only"},
        task_ids=evaluator.task_ids,
        max_new_tokens=4,
    )
    evidence = search.collect(version, "candidate")
    assert observed[0][0]["metadata"]["hebe_training"]["tokens_native"] is True
    projected = search.feedback(evidence)
    assert set(projected) == {"examples", "evidence_ids"}
    assert "metadata" not in projected["examples"][0]
    projected["examples"][0]["output"] = "mutated"
    assert search.feedback(evidence)["examples"][0]["output"] == "measured"
    from dataclasses import replace

    with pytest.raises(ValueError, match="differs"):
        search.feedback(replace(evidence, score=0))
    assert search.public_identity["authority"] == "search"
    assert search.public_identity["projection"] == {"fixture": "authorized-only"}
    assert not hasattr(evaluator, "feedback")  # Protected evaluator gains no feedback API.


def test_model_search_projection_requires_authorization_identity(evaluator_fixture, tmp_path):
    repository, _, evaluator = evaluator_fixture
    with pytest.raises(ValueError, match="authorized projection"):
        model_evaluation.DianaModelSearchEvaluator(
            repository,
            tmp_path / "search",
            evaluator.envelope,
            project=lambda records: {},
            projection_identity={},
            task_ids=evaluator.task_ids,
            max_new_tokens=4,
        )
