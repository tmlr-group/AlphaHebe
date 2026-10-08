"""Diagnosed checkpoint search with caller-bound training recipes and hard budgets.

Training effects stay in ModelOptimizationController; this owner validates agent
choices, retains authorized observations and gates candidates before promotion.
There is no automatic resume/retry of external training or evaluation dispatches.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, replace

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.control.model import _binding
from alphahebe.control.recording import RepositoryEvidenceCollector
from alphahebe.evidence.diagnosis import Diagnosis
from alphahebe.evidence.repair import assess_checks, bind_checks
from alphahebe.search.model.training import ModelSearchBudget, ModelTrainingRequest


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
        checkpoint.verify()
        self.repository.create_run(
            run_id,
            {
                "schema": "alphahebe.diagnosed-model-search.v1",
                "baseline": asdict(checkpoint),
                "recipes": {name: asdict(request) for name, request in recipes.items()},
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
                        key: value for key, value in asdict(request).items() if key != "checkpoint"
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
        if candidate_id not in self.feedback:
            raise ValueError("Candidate has no successful authorized search evidence")
        return copy.deepcopy(self.feedback[candidate_id])

    def record_diagnosis(self, candidate_id, evidence_ids, **claims):
        self._candidate(candidate_id, eligible=True)
        evidence = self.feedback[candidate_id]
        if not isinstance(evidence_ids, list) or len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("Diagnosis needs unique training evidence references")
        if not set(evidence_ids) <= set(evidence["evidence_ids"]):
            raise ValueError("Diagnosis references must belong to this parent's training evidence")
        name = f"diagnosis-{len(self.diagnoses) + 1:04d}"
        diagnosis = Diagnosis(
            name,
            candidate_id,
            self.rows[candidate_id]["artifact_digest"],
            tuple(evidence_ids),
            **claims,
        ).to_record()
        self.diagnoses[name] = diagnosis
        self._audit("model-diagnosis", parent=candidate_id, diagnostics=diagnosis)
        return {"diagnosis_id": name}

    def record_repair_checks(self, diagnosis_id, checks):
        diagnosis = self.diagnoses[diagnosis_id]
        if diagnosis.get("frozen"):
            raise ValueError("Repair expectations are frozen before training dispatch")
        evidence = self.feedback[diagnosis["candidate_id"]]
        bound = bind_checks(checks, evidence, diagnosis["evidence_ids"])
        if not any(check["kind"] == "repair" for check in bound):
            raise ValueError("Diagnosed training requires at least one repair expectation")
        diagnosis["repair_checks"] = bound
        self._audit("model-repair-checks", parent=diagnosis["candidate_id"], diagnostics=diagnosis)
        return {"diagnosis_id": diagnosis_id, "checks": copy.deepcopy(bound)}

    def train_model(self, parent_id, diagnosis_id, recipe_id):
        self._candidate(parent_id, eligible=True)
        diagnosis = self.diagnoses[diagnosis_id]
        if diagnosis["candidate_id"] != parent_id or not diagnosis.get("repair_checks"):
            raise ValueError("Training requires this parent's diagnosis and frozen output checks")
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
        request = replace(
            template,
            checkpoint=checkpoint,
            sampling=replace(
                template.sampling,
                policy=checkpoint.policy,
                round_id=f"{template.sampling.round_id}:{name}",
            ),
        )
        diagnosis = self.diagnoses[diagnosis_id]
        diagnosis["frozen"] = True
        self.jobs += 1
        self.steps += request.total_steps
        versions, execution_id = self.controller._train_candidate(
            self.run_id,
            request,
            self.versions[parent_id],
            key=f"model-search:{name}",
            trainer_binding=self.trainer_binding,
            diagnostics={
                "diagnosis": copy.deepcopy(diagnosis),
                "recipe_id": recipe_id,
                "repair_attempt": repair_attempt,
            },
        )
        self._bindings()
        self.versions[name] = versions[-1]
        self.checkpoints[name] = ModelCheckpoint.from_payload(
            self.repository.load_payload(versions[-1].version_id)
        )
        trained = self.checkpoints[name]
        if (
            trained.format != checkpoint.format
            or trained.policy.tokenizer_digest != checkpoint.policy.tokenizer_digest
            or trained.policy.chat_template_digest != checkpoint.policy.chat_template_digest
        ):
            raise ValueError("Model training changed the fixed format/tokenizer/template")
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
        self.checkpoints[candidate_id].verify()
        self.evaluations += 1
        evidence = self.collector.collect(self.versions[candidate_id], candidate_id)
        self._bindings()
        self.checkpoints[candidate_id].verify()
        if evidence.status != "complete":
            raise RuntimeError("Model search evaluation failed; no passing observation")
        projected = json.loads(json.dumps(self.project(evidence), allow_nan=False))
        if not isinstance(projected, dict) or set(projected) != {"examples", "evidence_ids"}:
            raise ValueError("Training projection must return examples and evidence_ids only")
        examples, refs = projected["examples"], projected["evidence_ids"]
        if (
            not isinstance(examples, list)
            or not isinstance(refs, list)
            or len(examples) != len(self.task_ids)
            or len(refs) != len(examples)
            or any(not isinstance(ref, str) or not ref for ref in refs)
            or len(set(refs)) != len(refs)
            or any(
                not isinstance(example, dict) or "public_input" not in example
                for example in examples
            )
            or tuple(example.get("task_id") for example in examples) != self.task_ids
        ):
            raise ValueError("Training observations must match the fixed ordered search tasks")
        self.feedback[candidate_id] = {
            **projected,
            "candidate_id": candidate_id,
            "artifact_digest": evidence.artifact_digest,
            "score": evidence.score,
        }
        row.update(score=evidence.score, status="eligible")
        if candidate_id != "baseline":
            diagnosis = self.diagnoses[row["diagnosis_id"]]
            acceptance = assess_checks(diagnosis["repair_checks"], projected)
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
