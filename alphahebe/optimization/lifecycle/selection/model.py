"""Diagnosed checkpoint search with caller-bound training recipes and hard budgets.

Training effects stay in ModelOptimizationController; this owner validates agent
choices, retains authorized observations and gates candidates before promotion.
There is no automatic resume/retry of external training or evaluation dispatches.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelSearchBudget,
    ModelTrainingRequest,
)
from alphahebe.optimization.lifecycle.evaluation.model import ModelAcceptance
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.model import _binding
from alphahebe.optimization.lifecycle.proposal.model_diagnosis import ModelDiagnosis
from alphahebe.optimization.lifecycle.proposal.model_mutation import ModelMutation


class ModelSearch:
    def __init__(
        self,
        controller,
        run_id,
        checkpoint,
        *,
        optimizer,
        recipes,
        search,
        feedback,
        feedback_identity,
        budget,
        max_repair_attempts,
    ):
        if not isinstance(checkpoint, ModelCheckpoint) or not isinstance(budget, ModelSearchBudget):
            raise TypeError("model search requires a checkpoint and ModelSearchBudget")
        if (
            not isinstance(recipes, dict)
            or not recipes
            or any(
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(request, ModelTrainingRequest)
                for name, request in recipes.items()
            )
        ):
            raise ValueError("Bind named, complete ModelTrainingRequest recipes")
        if (
            not callable(feedback)
            or not isinstance(feedback_identity, dict)
            or not feedback_identity
        ):
            raise ValueError("Search feedback requires an explicit authorized projection identity")
        if type(max_repair_attempts) is not int or max_repair_attempts < 0:
            raise ValueError("max_repair_attempts must be nonnegative")
        self.controller, self.run_id = controller, run_id
        self.repository = controller.repository
        self.recipes = dict(recipes)
        self.budget, self.max_repairs = budget, max_repair_attempts
        self.project = feedback
        self.trainer_binding = _binding(controller.trainer.public_identity)
        self.promotion_binding = _binding(controller.promotion.public_identity)
        self.search_binding = _binding(search.public_identity)
        self.search_owner = search
        self.task_ids = tuple(search.task_ids)
        if not self.task_ids or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("Search requires a nonempty unique authorized task set")
        self.promotion_task_ids = tuple(controller.promotion.task_ids)
        protected = set(self.promotion_task_ids)
        if set(self.task_ids) & protected:
            raise ValueError("search and protected promotion task IDs must be disjoint")
        for request in recipes.values():
            if request.checkpoint != checkpoint:
                raise ValueError("Every recipe must bind the frozen baseline checkpoint")
            if set(request.sampling.task_ids) & protected:
                raise ValueError("training and protected promotion task IDs must be disjoint")
            validate = getattr(controller.trainer, "validate_request", None)
            if validate is not None:
                validate(request)
        identities = [
            json.loads(binding)
            for binding in (self.trainer_binding, self.search_binding, self.promotion_binding)
        ]
        harnesses = [identity.get("harness_digest") for identity in identities]
        if any(harness is not None for harness in harnesses) and len(set(harnesses)) != 1:
            raise ValueError("training, search and promotion must bind the same harness")
        checkpoint.resolve_directory()
        self.repository.create_run(
            run_id,
            {
                "schema": "alphahebe.diagnosed-model-search.v1",
                "baseline": asdict(checkpoint),
                "recipes": {name: request.to_dict() for name, request in recipes.items()},
                "budget": asdict(budget),
                "max_repair_attempts": max_repair_attempts,
                "trainer": identities[0],
                "search": identities[1],
                "promotion": identities[2],
                "feedback": copy.deepcopy(feedback_identity),
                "optimizer": optimizer.identity,
            },
        )
        # create_run is idempotent; an identical existing run still cannot dispatch.
        if self.repository.list_attempts(run_id):
            raise RuntimeError("Model search already exists; automatic resume is unsupported")
        initial = self.repository.record_attempt(
            run_id=run_id, method_id="baseline", status="materialized", idempotency_key="baseline"
        )
        baseline = self.repository.commit_artifact(
            run_id=run_id,
            attempt_id=initial.attempt_id,
            payload=checkpoint.to_payload(),
            idempotency_key="baseline",
        )
        self.versions = {"baseline": baseline}
        self.checkpoints = {"baseline": checkpoint}
        self.rows = {
            "baseline": {"status": "proposed", "artifact_digest": baseline.artifact_digest}
        }
        self.feedback, self.diagnoses = {}, {}
        self.jobs = self.steps = self.evaluations = self.audit_cursor = 0
        self.candidate_versions, self.training_ids = [], []
        self.selected = self.fatal = None
        self.collector = RepositoryEvidenceCollector(
            search,
            self.repository,
            run_id=run_id,
            authority="search",
            envelope=json.loads(self.search_binding),
        )
        self.diagnosis = ModelDiagnosis(self.feedback, self.diagnoses)
        self.mutation = ModelMutation(controller, run_id, self.trainer_binding)
        self.acceptance = ModelAcceptance(self.collector, self.project, self.task_ids)

    def _bindings(self):
        if (
            _binding(self.controller.trainer.public_identity) != self.trainer_binding
            or _binding(self.search_owner.public_identity) != self.search_binding
            or _binding(self.controller.promotion.public_identity) != self.promotion_binding
            or tuple(self.search_owner.task_ids) != self.task_ids
            or tuple(self.controller.promotion.task_ids) != self.promotion_task_ids
        ):
            raise ValueError("Bound trainer/evaluator identity changed during model search")

    def _audit(self, method, *, parent=None, diagnostics=None, rejected=False):
        self.audit_cursor += 1
        self.repository.record_attempt(
            run_id=self.run_id,
            method_id=method,
            status="rejected" if rejected else "proposed",
            parent_version_ids=(self.versions[parent].version_id,) if parent else (),
            diagnostics=diagnostics or {},
            rejection_reason=method if rejected else None,
            idempotency_key=f"model-search-audit-{self.audit_cursor}",
        )

    def _candidate(self, name, *, eligible=False):
        if not isinstance(name, str) or name not in self.rows:
            raise ValueError("Unknown model candidate")
        row = self.rows[name]
        if eligible and row["status"] != "eligible":
            raise ValueError("Parent/selection requires a measured, accepted candidate")
        return row

    def read_state(self):
        return copy.deepcopy(
            {
                "candidates": self.rows,
                "recipes": {
                    name: {
                        key: value
                        for key, value in request.to_dict().items()
                        if key != "checkpoint"
                    }
                    for name, request in self.recipes.items()
                },
                "budget": {
                    **asdict(self.budget),
                    "training_jobs_used": self.jobs,
                    "training_steps_reserved": self.steps,
                    "evaluations_used": self.evaluations,
                },
                "max_repair_attempts": self.max_repairs,
                "selected": self.selected,
            }
        )

    def read_evidence(self, candidate_id):
        self._candidate(candidate_id)
        return self.diagnosis.read_evidence(candidate_id)

    def record_diagnosis(self, candidate_id, evidence_ids, **claims):
        self._candidate(candidate_id, eligible=True)
        diagnosis = self.diagnosis.record(
            candidate_id,
            self.rows[candidate_id]["artifact_digest"],
            evidence_ids,
            **claims,
        )
        self._audit("model-diagnosis", parent=candidate_id, diagnostics=diagnosis)
        return {"diagnosis_id": diagnosis["diagnosis_id"]}

    def record_repair_checks(self, diagnosis_id, checks):
        diagnosis = self.diagnosis.record_checks(diagnosis_id, checks)
        self._audit("model-repair-checks", parent=diagnosis["candidate_id"], diagnostics=diagnosis)
        return {"diagnosis_id": diagnosis_id, "checks": copy.deepcopy(diagnosis["repair_checks"])}

    def train_model(self, parent_id, diagnosis_id, recipe_id):
        self._candidate(parent_id, eligible=True)
        self.diagnosis.require_training_checks(parent_id, diagnosis_id)
        return self._train(parent_id, diagnosis_id, recipe_id, repair_attempt=0)

    def revise_model(self, candidate_id, recipe_id):
        row = self._candidate(candidate_id)
        if row["status"] != "repair_required":
            raise ValueError("Only a candidate awaiting repair may be revised")
        result = self._train(
            candidate_id, row["diagnosis_id"], recipe_id, repair_attempt=row["repair_attempt"] + 1
        )
        row["status"] = "superseded"
        return result

    def _train(self, parent_id, diagnosis_id, recipe_id, *, repair_attempt):
        self._bindings()
        if not isinstance(recipe_id, str) or recipe_id not in self.recipes:
            raise ValueError("Select a caller-authorized training recipe")
        template = self.recipes[recipe_id]
        if (
            self.jobs >= self.budget.max_training_jobs
            or self.steps + template.total_steps > self.budget.max_training_steps
        ):
            raise ValueError("Cumulative training job/step budget exhausted")
        if repair_attempt > self.max_repairs:
            raise ValueError("Model repair allowance exhausted")
        name = f"model-{self.jobs + 1:04d}"
        checkpoint = self.checkpoints[parent_id]
        request = self.mutation.prepare_request(template, checkpoint, name)
        diagnosis = self.diagnosis.freeze(diagnosis_id)
        self.jobs += 1
        self.steps += request.total_steps
        versions, execution_id = self.mutation.train(
            request,
            self.versions[parent_id],
            name,
            diagnosis=diagnosis,
            recipe_id=recipe_id,
            repair_attempt=repair_attempt,
        )
        self._bindings()
        self.versions[name] = versions[-1]
        self.checkpoints[name] = self.mutation.load_checkpoint(versions[-1])
        trained = self.checkpoints[name]
        self.mutation.verify_fixed_policy(trained, checkpoint)
        self.candidate_versions.extend(versions)
        self.training_ids.append(execution_id)
        self.rows[name] = {
            "status": "proposed",
            "parent_id": parent_id,
            "diagnosis_id": diagnosis_id,
            "repair_attempt": repair_attempt,
            "recipe_id": recipe_id,
            "artifact_digest": versions[-1].artifact_digest,
            "training_execution_id": execution_id,
        }
        return {"candidate_id": name, **copy.deepcopy(self.rows[name])}

    def evaluate_candidate(self, candidate_id):
        self._bindings()
        row = self._candidate(candidate_id)
        if row["status"] != "proposed":
            raise ValueError("Measure each candidate exactly once")
        if self.evaluations >= self.budget.max_evaluations:
            raise ValueError("Search evaluation budget exhausted")
        self.checkpoints[candidate_id].resolve_directory()
        self.evaluations += 1
        evidence = self.acceptance.collect(self.versions[candidate_id], candidate_id)
        self._bindings()
        projected = self.acceptance.project_evidence(evidence, self.checkpoints[candidate_id])
        self.feedback[candidate_id] = {
            **projected,
            "candidate_id": candidate_id,
            "artifact_digest": evidence.artifact_digest,
            "score": evidence.score,
        }
        row.update(score=evidence.score, status="eligible")
        if candidate_id != "baseline":
            diagnosis = self.diagnoses[row["diagnosis_id"]]
            acceptance = self.acceptance.assess(diagnosis["repair_checks"], projected)
            row["repair_acceptance"] = acceptance
            if acceptance["requires_repair"]:
                row["status"] = (
                    "repair_required" if row["repair_attempt"] < self.max_repairs else "rejected"
                )
        self._audit(
            "model-search-evaluation",
            parent=candidate_id,
            diagnostics={
                "candidate": copy.deepcopy(row),
                "feedback": copy.deepcopy(self.feedback[candidate_id]),
            },
            rejected=row["status"] == "rejected",
        )
        return {"candidate_id": candidate_id, **copy.deepcopy(row)}

    def finish(self, candidate_id, reason):
        self._candidate(candidate_id, eligible=True)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Selection requires an evidence-backed reason")
        self.selected = candidate_id
        self._audit("model-search-selection", parent=candidate_id, diagnostics={"reason": reason})
        return {"selected": candidate_id, "promotion_pending": True}

    def complete(self):
        if self.fatal is not None or self.selected is None:
            raise RuntimeError("Model optimizer did not finish a valid search; no promotion")
        self._bindings()
        self._candidate(self.selected, eligible=True)
        # Selecting baseline is a valid conservative choice, even after failed repairs.
        return self.controller._promote(
            self.run_id,
            self.versions["baseline"],
            self.versions[self.selected],
            self.candidate_versions,
            self.training_ids[-1] if self.training_ids else None,
            promotion_binding=self.promotion_binding,
            training_execution_ids=self.training_ids,
        )
