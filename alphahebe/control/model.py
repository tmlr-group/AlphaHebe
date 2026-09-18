"""Durable train → candidate → independent comparison, without trainer dependencies."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from typing import Protocol

from alphahebe.artifacts import ArtifactVersion
from alphahebe.control.contracts import EvidenceCollector
from alphahebe.control.promotion import gate_decision
from alphahebe.control.recording import RepositoryEvidenceCollector
from alphahebe.runs import RepositoryError, RunRepository
from alphahebe.runs.records import PromotionDecision, ReproductionReport, ReproductionStatus
from alphahebe.search.model.training import ModelTrainer, ModelTrainingRequest


class ModelPromotionCollector(EvidenceCollector, Protocol):
    @property
    def public_identity(self) -> dict: ...

    @property
    def task_ids(self) -> tuple[str, ...]: ...


@dataclass(frozen=True, slots=True)
class ModelOptimizationResult:
    run_id: str
    baseline_version: ArtifactVersion
    candidate_versions: tuple[ArtifactVersion, ...]
    selected_version: ArtifactVersion
    training_execution_id: str
    decision: PromotionDecision
    # Aggregate protected-evaluation scores for the report projection; the
    # item-level evidence itself stays private to the repository.
    incumbent_score: float | None = None
    candidate_score: float | None = None


class ModelOptimizationController:
    """One bounded training job. Repeated calls cannot silently rerun paid work."""

    def __init__(
        self, repository: RunRepository, trainer: ModelTrainer, promotion: ModelPromotionCollector
    ):
        self.repository = repository
        self.trainer = trainer
        self.promotion = promotion

    def run(self, run_id: str, request: ModelTrainingRequest) -> ModelOptimizationResult:
        if set(request.sampling.task_ids) & set(self.promotion.task_ids):
            raise ValueError("training and protected promotion task IDs must be disjoint")
        request.checkpoint.verify()
        trainer_binding = _binding(self.trainer.public_identity)
        promotion_binding = _binding(self.promotion.public_identity)
        training_harness = json.loads(trainer_binding).get("harness_digest")
        if training_harness is not None and training_harness != json.loads(promotion_binding).get(
            "harness_digest"
        ):
            raise ValueError("training and model promotion must use the same configured harness")
        repository = self.repository
        repository.create_run(
            run_id,
            {
                "schema": "alphahebe.model-optimization.v1",
                "request": asdict(request),
                "request_digest": request.digest,
                "trainer": json.loads(trainer_binding),
                "promotion": json.loads(promotion_binding),
            },
        )
        initial = repository.record_attempt(
            run_id=run_id, method_id="baseline", status="materialized", idempotency_key="baseline"
        )
        baseline = repository.commit_artifact(
            run_id=run_id,
            attempt_id=initial.attempt_id,
            payload=request.checkpoint.to_payload(),
            idempotency_key="baseline",
        )
        reservation = repository.reserve_execution(
            run_id=run_id,
            artifact_version_id=baseline.version_id,
            envelope={
                "authority": "training",
                "request_digest": request.digest,
                "trainer": json.loads(trainer_binding),
            },
            idempotency_key="training-job",
        )
        if not reservation.created:
            raise RepositoryError(
                "training job already exists; inspect its state instead of rerunning or resuming"
            )
        execution_id = reservation.execution.execution_id
        repository.record_attempt(
            run_id=run_id,
            method_id=request.algorithm,
            status="proposed",
            parent_version_ids=(baseline.version_id,),
            proposal={"training_execution_id": execution_id, "request_digest": request.digest},
            idempotency_key="training-request",
        )
        versions = []
        try:
            result = self.trainer.train(request, job_id=execution_id)
            if _binding(self.trainer.public_identity) != trainer_binding:
                raise ValueError("trainer binding changed during the job")
            result.verify(request)
            request.checkpoint.verify()
            parent = baseline
            for item in result.checkpoints:
                attempt = repository.record_attempt(
                    run_id=run_id,
                    method_id=request.algorithm,
                    status="materialized",
                    parent_version_ids=(parent.version_id,),
                    proposal={"training_execution_id": execution_id, "step": item.step},
                    diagnostics={
                        "request_digest": request.digest,
                        "receipt_sha256": result.receipt_sha256,
                        "receipt_path": result.receipt_path,
                        "retained_files": [asdict(item) for item in result.retained_files],
                        "provenance": dict(result.provenance),
                    },
                    idempotency_key=f"checkpoint-{item.step}",
                )
                parent = repository.commit_artifact(
                    run_id=run_id,
                    attempt_id=attempt.attempt_id,
                    payload=item.checkpoint.to_payload(),
                    parent_version_ids=(parent.version_id,),
                    mutation={
                        "kind": "model_weights",
                        "algorithm": request.algorithm,
                        "step": item.step,
                        "training_execution_id": execution_id,
                    },
                    idempotency_key=f"checkpoint-{item.step}",
                )
                versions.append(parent)
        except BaseException as exc:
            cancelled = not isinstance(exc, Exception)
            repository.finish_execution(
                execution_id,
                status="cancelled" if cancelled else "failed",
                error=f"{type(exc).__name__}: training failed; incumbent unchanged",
            )
            repository.record_attempt(
                run_id=run_id,
                method_id=request.algorithm,
                status="rejected",
                parent_version_ids=(baseline.version_id,),
                rejection_reason="training_cancelled" if cancelled else "training_failed",
                diagnostics={"training_execution_id": execution_id},
                idempotency_key="training-failure",
            )
            raise
        repository.finish_execution(
            execution_id,
            status="complete",
            evidence_ref=f"training-receipt://sha256/{result.receipt_sha256}",
            cost=asdict(result.cost),
            runtime_checkpoint_ref=versions[-1].artifact_ref,
            reproduction=ReproductionReport(
                runtime_resume=ReproductionStatus(
                    "blocked",
                    "Training resume is unsupported; model evaluation replay is separate.",
                )
            ),
        )
        collector = RepositoryEvidenceCollector(
            self.promotion,
            repository,
            run_id=run_id,
            authority="promotion",
            envelope=json.loads(promotion_binding),
        )
        if _binding(self.promotion.public_identity) != promotion_binding:
            raise ValueError("protected evaluator changed after training started")
        incumbent = collector.collect(baseline, "incumbent")
        if incumbent.status != "complete":
            raise RuntimeError("independent baseline evaluation failed; no promotion is authorized")
        candidate = collector.collect(versions[-1], "candidate")
        if _binding(self.promotion.public_identity) != promotion_binding:
            raise ValueError("protected evaluator changed during the comparison")
        selected, reason = gate_decision(incumbent, candidate)
        chosen = versions[-1] if selected == "candidate" else baseline
        decision = repository.record_promotion(
            run_id=run_id,
            incumbent_execution_id=collector.execution_id_for("incumbent"),
            candidate_execution_id=collector.execution_id_for("candidate"),
            selected_version_id=chosen.version_id,
            outcome="rejected"
            if candidate.status != "complete"
            else "promoted"
            if selected == "candidate"
            else "retained",
            reason=reason,
            idempotency_key="model-promotion",
        )
        return ModelOptimizationResult(
            run_id,
            baseline,
            tuple(versions),
            chosen,
            execution_id,
            decision,
            incumbent_score=incumbent.score,
            candidate_score=candidate.score if candidate.status == "complete" else None,
        )


def _binding(identity) -> str:
    return json.dumps(
        copy.deepcopy(dict(identity)), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
