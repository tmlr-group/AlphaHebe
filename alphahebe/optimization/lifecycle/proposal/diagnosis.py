"""Evidence-bound diagnosis and read-only training feedback access.

Collaborators use the search owner's canonical state. Declaring a check is not
measuring it; protected final acceptance observations are never supplied here.
"""

import copy

from alphahebe._internal import deterministic_json
from alphahebe.optimization.evidence.changes import align_diagnosis, compare_execution_steps
from alphahebe.optimization.evidence.diagnosis import Diagnosis
from alphahebe.optimization.evidence.repair import bind_checks
from alphahebe.optimization.lifecycle.strategies import EvidencePagingState


class WorkflowDiagnosis:
    """Diagnosis interface for complete-envelope search."""

    def __init__(self, state):
        self.state = state

    def read_evidence(self, args):
        state = self.state
        name = args["candidate_id"]
        state._candidate(name, measured=True)
        return state.feedback[name]

    def record(self, args):
        state = self.state
        name = args["candidate_id"]
        row = state._candidate(name, measured=True)
        refs = args["evidence_ids"]
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs):
            raise ValueError("evidence_ids must be a nonempty string list")
        if len(set(refs)) != len(refs) or not set(refs) <= set(
            state.feedback[name]["evidence_ids"]
        ):
            raise ValueError("Diagnosis references must belong to this candidate's evaluation")
        diagnosis = Diagnosis(
            diagnosis_id=f"diagnosis-{len(state.diagnoses) + 1:04d}",
            candidate_id=name,
            artifact_digest=row["artifact_digest"],
            evidence_ids=tuple(refs),
            **{
                key: args[key]
                for key in (
                    "finding",
                    "hypothesis",
                    "proposed_change",
                    "validation_plan",
                )
            },
        )
        state.diagnoses[diagnosis.diagnosis_id] = diagnosis.to_record()
        state.diagnosis_observations[diagnosis.diagnosis_id] = copy.deepcopy(
            state.feedback[name].get("examples", [])
        )
        return {"diagnosis_id": diagnosis.diagnosis_id}

    def require_parent(self, parent, diagnosis_id):
        """Bind a proposal to the diagnosed parent before search authorizes it."""
        diagnosis = self.state.diagnoses.get(diagnosis_id)
        if diagnosis is None or diagnosis["candidate_id"] != parent:
            raise ValueError("Proposal needs a diagnosis of this exact parent")
        return diagnosis

    def record_targets(self, args):
        state = self.state
        diagnosis = state.diagnoses.get(args["diagnosis_id"])
        if diagnosis is None:
            raise ValueError("Unknown diagnosis")
        if any(row.get("diagnosis_id") == args["diagnosis_id"] for row in state.rows.values()):
            raise ValueError("Diagnosis targets are fixed after proposing")
        targets = args["component_ids"]
        if (
            not isinstance(targets, list)
            or not targets
            or any(
                not isinstance(name, str) or name not in state.owner.component_map
                for name in targets
            )
            or len(set(targets)) != len(targets)
            or not isinstance(args["indirect_change_reason"], str)
        ):
            raise ValueError("Choose unique declared component IDs and an explicit indirect reason")
        diagnosis.update(
            component_ids=list(targets),
            indirect_change_reason=args["indirect_change_reason"],
        )
        return {"diagnosis_id": args["diagnosis_id"], "component_ids": list(targets)}

    def alignment(self, diagnosis_id, parent, files, *, revision_reason=None):
        state = self.state
        diagnosis = copy.deepcopy(state.diagnoses[diagnosis_id])
        if revision_reason is not None:
            diagnosis["indirect_change_reason"] = revision_reason
        return align_diagnosis(
            state.owner.component_map,
            diagnosis,
            state.rows[parent]["files"],
            files,
        )

    def read_change_comparison(self, args):
        state = self.state
        name, index = args["candidate_id"], args["occurrence_index"]
        if type(index) is not int or index < 0:
            raise ValueError("Unknown comparison occurrence index")
        if args["source"] == "preservation":
            pairs = getattr(state, "preservation_observations", {}).get(name, [])
            if index >= len(pairs):
                raise ValueError("No authorized paired preservation occurrence")
            before, after = pairs[index]["before"], pairs[index]["after"]
        elif args["source"] == "repair":
            observations = state.repair_observations.get(name, [])
            if index >= len(observations):
                raise ValueError("No authorized measured repair occurrence")
            after = observations[index]
            occurrence = sum(
                row.get("task_id") == after.get("task_id") for row in observations[:index]
            )
            matching = [
                row
                for row in state.repair_parent_observations[name]
                if row.get("task_id") == after.get("task_id")
            ]
            if occurrence >= len(matching):
                raise ValueError("No matching original diagnosis occurrence")
            before = matching[occurrence]
        else:
            raise ValueError("Comparison source must be repair or preservation")
        return {
            **compare_execution_steps(before, after, state.owner.component_map),
            "candidate_id": name,
            "parent_id": state.rows[name]["parent"],
            "alignment": copy.deepcopy(state.rows[name].get("diagnosis_alignment")),
        }

    def record_checks(self, args):
        state = self.state
        diagnosis = state.diagnoses.get(args["diagnosis_id"])
        if diagnosis is None:
            raise ValueError("Unknown diagnosis")
        if any(row.get("diagnosis_id") == args["diagnosis_id"] for row in state.rows.values()):
            raise ValueError("Declare repair expectations before proposing a candidate")
        self.read_evidence({"candidate_id": diagnosis["candidate_id"]})
        evidence = state.feedback[diagnosis["candidate_id"]]
        checks = bind_checks(args["checks"], evidence, diagnosis["evidence_ids"])
        diagnosis["repair_checks"] = checks
        return {"diagnosis_id": args["diagnosis_id"], "checks": copy.deepcopy(checks)}

    def read_repair_evidence(self, args):
        state = self.state
        name = args["candidate_id"]
        if name not in state.repair_observations:
            raise ValueError("No independently measured repair feedback for this candidate")
        index = args["occurrence_index"]
        examples = state.repair_observations[name]
        if not examples:
            raise ValueError(
                "No authorized repair observations (count=0). Do not repeat this read with an "
                "index. Follow the measured feedback and hebe_acceptance.next_action; "
                "repair_required may require a new revision without repair observations. "
                "Checks cannot be added after proposing."
            )
        if type(index) is not int or not 0 <= index < len(examples):
            raise ValueError(
                f"Unknown repair observation index; available count={len(examples)}, "
                f"valid indices are 0 through {len(examples) - 1}"
            )
        return {
            "candidate_id": name,
            "artifact_digest": state.rows[name]["artifact_digest"],
            "example": copy.deepcopy(examples[index]),
            "count": len(examples),
        }


class BatchDiagnosis(WorkflowDiagnosis):
    """Diagnosis interface for ordered GEPA/Meta-Harness search."""

    def record(self, args):
        state = self.state
        if (
            not state.pending
            or state.pending["kind"] != "reflection"
            or args["candidate_id"] != state.pending["parent"]
        ):
            message = "Diagnose the current reflection parent"
            if state.pending and state.pending["kind"] == "reflection":
                message += f" ({state.pending['parent']!r})"
                if state.pending.get("candidate_id") is not None:
                    message += (
                        f"; {state.pending['candidate_id']!r} is the outstanding revision. "
                        "Use revise_candidate with its inherited diagnosis and frozen checks, "
                        "then evaluate the returned new candidate; no new diagnosis is needed"
                    )
            raise ValueError(message)
        result = super().record(args)
        state.diagnoses[result["diagnosis_id"]]["iteration"] = state.iteration
        return result

    def require_parent(self, parent, diagnosis_id):
        diagnosis = self.state.diagnoses.get(diagnosis_id)
        if (
            diagnosis is None
            or diagnosis["candidate_id"] != parent
            or diagnosis.get("iteration") != self.state.iteration
        ):
            raise ValueError("Proposal needs a diagnosis from this exact reflection batch")
        return diagnosis

    def read_evidence(self, args):
        state = self.state
        if (
            not state.pending
            or state.pending["kind"] != "reflection"
            or args["candidate_id"] != state.pending["parent"]
        ):
            raise ValueError("begin_iteration exposes only the current authorized reflection batch")
        evidence = super().read_evidence(args)
        return self.reflection_view(evidence)

    def read_preservation_evidence(self, args):
        state = self.state
        observations = state.preservation_observations.get(args["candidate_id"], [])
        index = args["occurrence_index"]
        if type(index) is not int or not 0 <= index < len(observations):
            raise ValueError("Unknown preservation observation index")
        return copy.deepcopy(observations[index])

    def reflection_view(self, evidence):
        state = self.state
        if state.owner.features.diagnosis.evidence_page_size is None:
            return copy.deepcopy(evidence)
        paging = self._paging_state()
        examples = evidence["examples"]
        return {
            key: copy.deepcopy(value) for key, value in evidence.items() if key != "examples"
        } | {
            "example_count": len(examples),
            "example_summaries": [
                copy.deepcopy(row.get("summary", {"task_id": row["task_id"]})) for row in examples
            ],
            "detail_access": "read_evidence_page",
            "page_size": paging.page_size,
            "page_char_budget": state.owner.features.diagnosis.evidence_page_char_budget,
        }

    def read_evidence_page(self, args):
        state = self.state
        if (
            not state.pending
            or state.pending["kind"] != "reflection"
            or args["candidate_id"] != state.pending["parent"]
        ):
            raise ValueError("Read pages only for the current reflection parent")
        if state.owner.features.diagnosis.evidence_page_size is None:
            raise ValueError("Evidence paging is not configured")
        examples = state.feedback[args["candidate_id"]]["examples"]
        start = args["start"]
        if type(start) is not int or start < 0 or start >= len(examples):
            raise ValueError("start must identify an available evidence example")
        paging = self._paging_state()
        end = min(start + paging.page_size, len(examples))
        result = {
            "candidate_id": args["candidate_id"],
            "start": start,
            "end": end,
            "next_start": end if end < len(examples) else None,
            "examples": copy.deepcopy(examples[start:end]),
        }
        rendered = len(deterministic_json.dumps(result))
        policy = state.owner.features.diagnosis.paging_policy
        next_paging, action = policy.observe(paging, rendered)
        state.evidence_paging = next_paging
        result["paging"] = {
            "characters": rendered,
            "char_budget": policy.char_budget,
            "page_size": paging.page_size,
            "next_page_size": next_paging.page_size,
            "action": action or "hold",
        }
        return result

    def _paging_state(self):
        state = self.state
        paging = getattr(state, "evidence_paging", None)
        if paging is None:
            size = state.owner.features.diagnosis.evidence_page_size
            if size is None:
                raise ValueError("Evidence paging is not configured")
            paging = EvidencePagingState(size, size)
            state.evidence_paging = paging
        return paging
