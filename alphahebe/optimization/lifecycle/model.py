"""Durable train → candidate → independent comparison, without trainer dependencies."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from typing import Protocol

from alphahebe.artifacts import ArtifactVersion
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.optimization.lifecycle.contracts.control import EvidenceCollector
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainer, ModelTrainingRequest
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.selection.promotion import gate_decision
from alphahebe.runs import RepositoryError, RunRepository
from alphahebe.runs.records import PromotionDecision, ReproductionReport, ReproductionStatus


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
    training_execution_id: str | None
    decision: PromotionDecision
    training_execution_ids: tuple[str, ...] = ()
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
        request.checkpoint.resolve_directory()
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
                "request": request.to_dict(),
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
        versions, execution_id = self._train_candidate(
            run_id, request, baseline, key="training-job", trainer_binding=trainer_binding
        )
        return self._promote(
            run_id,
            baseline,
            versions[-1],
            versions,
            execution_id,
            promotion_binding=promotion_binding,
        )

    def _train_candidate(
        self, run_id, request, baseline, *, key, trainer_binding, diagnostics=None
    ):
        repository = self.repository
        request.checkpoint.resolve_directory()
        if (
            ModelCheckpoint.from_payload(repository.load_payload(baseline.version_id))
            != request.checkpoint
        ):
            raise ValueError("Training checkpoint differs from its committed parent")
        if _binding(self.trainer.public_identity) != trainer_binding:
            raise ValueError("trainer binding changed before dispatch")
        reservation = repository.reserve_execution(
            run_id=run_id,
            artifact_version_id=baseline.version_id,
            envelope={
                "authority": "training",
                "request_digest": request.digest,
                "trainer": json.loads(trainer_binding),
            },
            idempotency_key=key,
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
            diagnostics=diagnostics or {},
            idempotency_key=f"{key}:request",
        )
        versions = []
        try:
            result = self.trainer.train(request, job_id=execution_id)
            if _binding(self.trainer.public_identity) != trainer_binding:
                raise ValueError("trainer binding changed during the job")
            result.resolve(request)
            request.checkpoint.resolve_directory()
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
                    idempotency_key=f"{key}:checkpoint-{item.step}",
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
                    idempotency_key=f"{key}:checkpoint-{item.step}",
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
                idempotency_key=f"{key}:failure",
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
        return tuple(versions), execution_id

    def _promote(
        self,
        run_id,
        baseline,
        candidate_version,
        versions,
        execution_id,
        *,
        promotion_binding,
        training_execution_ids=None,
    ):
        repository = self.repository
        collector = RepositoryEvidenceCollector(
            self.promotion,
            repository,
            run_id=run_id,
            authority="promotion",
            envelope=json.loads(promotion_binding),
        )
        if _binding(self.promotion.public_identity) != promotion_binding:
            raise ValueError("protected evaluator changed after training started")
        baseline_model = ModelCheckpoint.from_payload(repository.load_payload(baseline.version_id))
        candidate_model = ModelCheckpoint.from_payload(
            repository.load_payload(candidate_version.version_id)
        )
        baseline_model.resolve_directory()
        candidate_model.resolve_directory()
        incumbent = collector.collect(baseline, "incumbent")
        if incumbent.status != "complete":
            raise RuntimeError("independent baseline evaluation failed; no promotion is authorized")
        if _binding(self.promotion.public_identity) != promotion_binding:
            raise ValueError("protected evaluator changed during baseline evaluation")
        candidate = collector.collect(candidate_version, "candidate")
        if _binding(self.promotion.public_identity) != promotion_binding:
            raise ValueError("protected evaluator changed during the comparison")
        baseline_model.resolve_directory()
        candidate_model.resolve_directory()
        selected, reason = gate_decision(incumbent, candidate)
        if (
            candidate.status == "complete"
            and incumbent.evaluator_digest == candidate.evaluator_digest
            and baseline_model.policy == candidate_model.policy
        ):
            selected, reason = "incumbent", "no_change"
        chosen = candidate_version if selected == "candidate" else baseline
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
            training_execution_ids=(
                tuple(training_execution_ids)
                if training_execution_ids is not None
                else ((execution_id,) if execution_id else ())
            ),
            incumbent_score=incumbent.score,
            candidate_score=candidate.score if candidate.status == "complete" else None,
        )

    def optimize(
        self,
        run_id,
        checkpoint,
        *,
        optimizer,
        recipes,
        search,
        feedback,
        feedback_identity,
        budget,
        max_repair_attempts=1,
    ):
        """Run diagnosed model search; held-out evaluation starts after agent exit.

        The caller owns one run lock and binds complete training recipes, search
        projections and resource limits. Existing runs cannot be resumed here.
        """
        from alphahebe.optimization.lifecycle.selection.model import ModelSearch

        state = ModelSearch(
            self,
            run_id,
            checkpoint,
            optimizer=optimizer,
            recipes=recipes,
            search=search,
            feedback=feedback,
            feedback_identity=feedback_identity,
            budget=budget,
            max_repair_attempts=max_repair_attempts,
        )
        try:
            optimizer.optimize(state)
            return state.complete()
        except BaseException as error:
            state._audit(
                "model-pipeline-failed"
                if isinstance(error, Exception)
                else "model-pipeline-cancelled",
                diagnostics={"error_type": type(error).__name__},
                rejected=True,
            )
            raise


def _binding(identity) -> str:
    return json.dumps(
        copy.deepcopy(dict(identity)), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
