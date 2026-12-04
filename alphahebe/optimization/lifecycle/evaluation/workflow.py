"""Actual workflow measurements, output checks and paired preservation audits.

Execution uses the caller-bound runner, including its receipt/replay contract.
Search consumes measured results and separately decides continuation/admission.
"""

import copy
import math
from dataclasses import asdict

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence.repair import assess_checks, compare_training_outputs
from alphahebe.optimization.lifecycle._internal.tool_schema import _finite
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch


class WorkflowAcceptance:
    """Acceptance interface for complete-envelope search."""

    def __init__(self, state):
        self.state = state

    def assess_repair(self, name, evidence):
        state = self.state
        row = state.rows[name]
        diagnosis = state.diagnoses.get(row.get("diagnosis_id"))
        if diagnosis is None or not state.owner.features.acceptance.output_checks:
            return None
        result = assess_checks(diagnosis.get("repair_checks", []), evidence)
        result.update(
            candidate_id=name,
            artifact_digest=row["artifact_digest"],
            diagnosis_id=row["diagnosis_id"],
            next_action="Declared repair expectations are unresolved in this measurement; "
            "this is not a successful repair. Follow hebe_acceptance.next_action for the "
            "configured revision policy."
            if result["requires_repair"]
            else "Declared repair expectations met in this measurement; not proof of stability.",
        )
        # Retain only cases authorized by this diagnosis, not full-selection data.
        state.repair_observations[name] = copy.deepcopy(
            [
                example
                for example in evidence.get("examples", [])
                if example.get("task_id") in {c["task_id"] for c in result["checks"]}
            ]
        )
        state.repair_parent_observations[name] = copy.deepcopy(
            state.diagnosis_observations.get(row["diagnosis_id"], [])
        )
        result["repair_observation_count"] = len(state.repair_observations[name])
        if not result["repair_observation_count"]:
            result["next_action"] = (
                "No repair checks were declared before proposing; "
                if not result["checks"]
                else "This measurement contains no authorized repair observations; "
            ) + (
                "zero repair observation indices are available. Do not repeat read_repair_evidence "
                "or add checks after proposing. Follow hebe_acceptance.next_action using the "
                "authorized measured feedback; if repair_required, submit changed allowlisted "
                "files through revise_candidate within the original scope and budget. "
                "Unverified checks are not a successful repair."
            )
        row["repair_acceptance"] = copy.deepcopy(result)
        return result

    def measure_candidate(self, args):
        state = self.state
        name = args["candidate_id"]
        row = state.rows[name]
        row["status"] = "running"
        try:
            result = state.runner.run(
                state.candidates[name],
                candidate_id=name,
                **({"artifact_candidate_id": name} if "version_id" in row else {}),
                parent_id=row["parent"],
                timeout_s=state.owner.trial_timeout_s,
            )
            if result.artifact_digest != row["artifact_digest"]:
                raise ValueError("Measurement does not match the submitted candidate")
            details = (
                state.owner.feedback(result) if state.owner.feedback else dict(result.diagnostics)
            )
            if not isinstance(details, dict):
                raise ValueError("Training feedback projection must be a mapping")
            if set(details) - {"per_task", "traces", "examples", "evidence_ids"}:
                raise ValueError(
                    "Unexpected training projection fields; bind an explicit projection"
                )
            per_task = details.get("per_task")
            if not isinstance(per_task, dict) or not per_task:
                raise ValueError(
                    "Search requires per-task measurements, not a fabricated scalar example"
                )
            scores = {}
            for key, value in per_task.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("Task IDs must be nonempty strings")
                scores[key] = _finite(value, f"task score {key}")
            keys = set(scores)
            if state.task_ids is not None and keys != state.task_ids:
                raise ValueError("Candidate and parent were evaluated on different tasks")
            state.task_ids = keys
            measured = _finite(result.score, "score")
            if not math.isclose(
                measured,
                sum(scores.values()) / len(scores),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError("v1 Skill search requires the unweighted mean of per-task rewards")
            refs = details.get("evidence_ids", [result.candidate_id])
            if (
                not isinstance(refs, list)
                or not refs
                or any(not isinstance(ref, str) or not ref for ref in refs)
            ):
                raise ValueError("Invalid evidence reference list")
            feedback = {
                **details,
                "evidence_ids": refs,
                "candidate_id": name,
                "artifact_digest": result.artifact_digest,
                "score": measured,
            }
            # Detach all model-facing mutable containers from trusted adapter state.
            state.feedback[name] = copy.deepcopy(feedback)
            row.update(
                status="evaluated",
                score=measured,
                per_task=scores,
                trial_id=result.candidate_id,
                cost_seconds=result.cost_seconds,
            )
            state.evaluation_order.append(name)
            return feedback
        except BaseException as exc:
            row["status"] = "failed"
            state.fatal = exc
            raise


class BatchAcceptance(WorkflowAcceptance):
    """Acceptance interface for ordered GEPA/Meta-Harness search."""

    def measure(self, name, split, ids, phase):
        state = self.state
        batch = SearchBatch(split, tuple(ids))
        label = f"measurement-{len(state.measurements):06d}"
        parent = state.rows[name].get("parent")
        parent_label = state.rows[parent].get("measurement_label") if parent else None
        try:
            measured = state.runner.run(
                state.candidates[name],
                candidate_id=label,
                **({"artifact_candidate_id": name} if "version_id" in state.rows[name] else {}),
                parent_id=parent_label,
                timeout_s=state.owner.trial_timeout_s,
                batch=batch,
            )
            # A projector can mutate nested diagnostic lists in place. Snapshot
            # evaluator-owned observations before calling that extension point.
            canonical = copy.deepcopy(dict(measured.diagnostics))
            projected = (
                state.owner.feedback(measured)
                if state.owner.feedback
                else dict(measured.diagnostics)
            )
            if measured.artifact_digest != state.rows[name]["artifact_digest"]:
                raise ValueError("Batch measurement has the wrong artifact")
            if digest(projected.get("batch")) != digest(asdict(batch)):
                raise ValueError("Evaluator did not execute the requested ordered batch")
            scores = projected.get("scores")
            if not isinstance(scores, list) or len(scores) != len(ids):
                raise ValueError("Batch scores must correspond to every requested occurrence")
            scores = [_finite(x, "batch score") for x in scores]
            # Projections can enrich reflection but never redefine measurements.
            if (
                digest(canonical.get("batch")) != digest(asdict(batch))
                or canonical.get("scores") != scores
                or canonical.get("evidence_ids") != projected.get("evidence_ids")
            ):
                raise ValueError("Projected batch observations differ from evaluator evidence")
            if abs(sum(scores) / len(scores) - measured.score) > 1e-9:
                raise ValueError("Batch aggregate differs from its ordered scores")
            refs = projected.get("evidence_ids")
            if (
                not isinstance(refs, list)
                or len(refs) != len(scores)
                or any(not isinstance(x, str) or not x for x in refs)
            ):
                raise ValueError("Each batch occurrence requires an evidence reference")
            if split == "selection":
                projected = {
                    "batch": asdict(batch),
                    "scores": scores,
                    "evidence_ids": refs,
                }
            else:
                examples = projected.get("examples")
                if (
                    not isinstance(examples, list)
                    or len(examples) != len(ids)
                    or any(not isinstance(row, dict) for row in examples)
                    or [row.get("task_id") for row in examples] != list(ids)
                ):
                    raise ValueError("Reflection requires ordered per-example training evidence")
            projected = {
                **projected,
                "candidate_id": name,
                "artifact_digest": measured.artifact_digest,
                "score": measured.score,
            }
            state.measurements.append(
                {
                    "name": name,
                    "label": label,
                    "parent_label": parent_label,
                    "batch": asdict(batch),
                    "phase": phase,
                    "feedback": copy.deepcopy(projected),
                }
            )
            state.rows[name]["measurement_label"] = label
            return projected
        except BaseException as exc:
            state.rows[name]["status"] = "failed"
            state.fatal = exc
            raise

    def audit_preservation(self, name, step):
        state = self.state
        ids = step.get("preservation_ids", [])
        if not ids:
            result = {
                "status": "not_run",
                "reason": "Disabled or no extra training tasks",
            }
        else:
            if state.owner.search_config.strategy == "sequential-repair":
                if "preservation_parent_evidence" not in step:
                    step["preservation_parent_evidence"] = self.measure(
                        step["parent"], "train", ids, "preservation_parent"
                    )
                before = step["preservation_parent_evidence"]
            else:
                before = self.measure(step["parent"], "train", ids, "preservation_parent")
            after = self.measure(name, "train", ids, "preservation_candidate")
            observations = compare_training_outputs(before, after)
            if state.owner.scoring_config.quality_direction == "minimize":
                for observation in observations:
                    if observation["status"] in {"better", "worse"}:
                        observation["status"] = (
                            "better" if observation["status"] == "worse" else "worse"
                        )
            state.preservation_observations[name] = observations
            result = {
                "status": "measured",
                "example_ids": list(ids),
                "parent_evidence_ids": list(before["evidence_ids"]),
                "candidate_evidence_ids": list(after["evidence_ids"]),
                "counts": {
                    status: sum(row["status"] == status for row in observations)
                    for status in ("worse", "better", "unchanged", "unverified")
                },
                "correct_to_incorrect": sum(row["correct_to_incorrect"] for row in observations),
                "cases": [
                    {key: value for key, value in row.items() if key not in {"before", "after"}}
                    for row in observations
                ],
                "next_action": "Inspect worse/unverified cases and changed rules before the next "
                "repair. This audit does not change admission, selection or parent sampling.",
            }
        if state.owner.search_config.strategy == "sequential-repair":
            result["next_action"] = (
                "Inspect measured extra-task feedback against the frozen original parent."
                + state.owner.scoring_config.guidance
            )
        state.rows[name]["preservation_audit"] = copy.deepcopy(result)
        return result
