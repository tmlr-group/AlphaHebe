"""Search scheduling, candidate state, admission policy and controlled tool grants.

Diagnosis, mutation and acceptance are explicit collaborators. This owner alone
chooses feature combinations, applies revision policy and ranks/selects measured candidates.
Recovery replays the same tool protocol against this canonical state.
"""

import copy

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.optimization.lifecycle._internal.tool_schema import _TEXT, _object
from alphahebe.optimization.lifecycle.contracts.session import OptimizerTool
from alphahebe.optimization.lifecycle.evaluation.workflow import WorkflowAcceptance
from alphahebe.optimization.lifecycle.proposal.diagnosis import WorkflowDiagnosis
from alphahebe.optimization.lifecycle.proposal.mutation import WorkflowMutation
from alphahebe.optimization.lifecycle.proposal.text_edits import EDIT_JUSTIFICATIONS_SCHEMA
from alphahebe.optimization.lifecycle.selection.frontier import coverage_frontier


class WorkflowSearch:
    """One trusted session's candidate, evidence and request validation state."""

    def __init__(self, owner, incumbent, budget, runner):
        self.owner, self.budget, self.runner = owner, budget, runner
        self.diagnosis = WorkflowDiagnosis(self)
        self.mutation = WorkflowMutation(self)
        self.acceptance = WorkflowAcceptance(self)
        self.candidates = {"baseline": incumbent}
        self.rows = {
            "baseline": {
                "parent": None,
                "status": "proposed",
                "artifact_digest": owner.adapter.candidate_digest(incumbent),
                "files": owner.adapter.files(incumbent),
            }
        }
        self.feedback = {}
        self.diagnoses = {}
        self.repair_observations = {}
        self.diagnosis_observations = {}
        self.repair_parent_observations = {}
        self.evaluation_order = []
        self.events = []
        self.calls = 0
        self.selected = None
        self.reason = None
        self.fatal = None
        self.task_ids = None
        self.strategy_id = (
            owner.features.options[0].id if len(owner.features.options) == 1 else None
        )
        self.strategy_history = []
        self.event_sink = lambda event: None
        self.mutation.register("baseline")

    @property
    def strategy(self):
        return next(
            (option for option in self.owner.features.options if option.id == self.strategy_id),
            None,
        )

    def _candidate(self, name, *, measured=False):
        if not isinstance(name, str) or name not in self.rows:
            raise ValueError("Unknown candidate_id")
        if measured and self.rows[name]["status"] != "evaluated":
            raise ValueError("Candidate has no successful measurement")
        return self.rows[name]

    def _eligible(self):
        eligible = {}
        for name, row in self.rows.items():
            if row["status"] != "evaluated":
                continue
            if row.get("hebe_acceptance", {}).get("status") in {"repair_required", "rejected"}:
                continue
            parent = row["parent"]
            admission = row.get("strategy", self.owner.features.options[0].identity)["search"][
                "admission"
            ]
            if admission == "strict-improvement" and parent is not None:
                if (
                    parent not in eligible
                    or not self._comparison(parent, name)["strictly_improved"]
                ):
                    continue
            eligible[name] = row
        return eligible

    def _frontier(self):
        return coverage_frontier(self._eligible(), seed=self.owner.seed + len(self.candidates) - 1)

    def _state(self, args):
        state = {
            "features": self.owner.features.identity,
            "active_strategy_id": self.strategy_id,
            "active_strategy": self.strategy.identity if self.strategy else None,
            "evaluation_unit": "complete-search-envelope",
            "search_config": self.owner.search_config.identity,
            "scoring_config": self.owner.scoring_config.identity,
            "candidates": {
                name: {key: value for key, value in row.items() if key != "files"}
                for name, row in self.rows.items()
            },
            "frontier": self._frontier(),
            "budget": {
                "max_trials": self.budget.max_trials,
                "trials_used": self.runner.trials_used,
                "tool_calls_remaining": self.owner.max_tool_calls - self.calls,
            },
            "diagnoses": self.diagnoses,
            "component_map": copy.deepcopy(self.owner.component_map),
            "edit_policy": self.owner.edit_policy.identity,
            "repair_feedback": {
                name: copy.deepcopy(row["repair_acceptance"])
                for name, row in self.rows.items()
                if "repair_acceptance" in row
            },
            "selected": self.selected,
        }
        state["strategy_history"] = copy.deepcopy(self.strategy_history)
        return state

    def _read_state(self, args):
        """Project explicitly requested JSON paths from the same authorized state.

        Build through the virtual state method so batch-specific fields remain
        available. The no-argument response retains its existing wire format.
        """
        paths = args.get("paths")
        if paths is None:
            if "paths" in args:
                raise ValueError("paths must be a nonempty list of nonempty JSON paths")
            return self._state({})
        if not isinstance(paths, list) or not paths:
            raise ValueError("paths must be a nonempty list of nonempty JSON paths")
        for path in paths:
            if (
                not isinstance(path, list)
                or not path
                or any(
                    type(part) not in (str, int) or (type(part) is int and part < 0)
                    for part in path
                )
            ):
                raise ValueError("Each path requires string keys or nonnegative integer indices")
        state = self._state({})
        values = []
        for path in paths:
            value = state
            for part in path:
                if isinstance(value, dict) and type(part) is str and part in value:
                    value = value[part]
                elif isinstance(value, list | tuple) and type(part) is int and part < len(value):
                    value = value[part]
                else:
                    raise ValueError(f"Unknown state path: {path!r}")
            values.append({"path": path, "value": copy.deepcopy(value)})
        return {"values": values}

    def _select_strategy(self, args):
        self._candidate("baseline", measured=True)
        chosen = next(
            (option for option in self.owner.features.options if option.id == args["strategy_id"]),
            None,
        )
        if chosen is None:
            raise ValueError("Choose a caller-authorized strategy_id")
        if any(row["status"] in {"proposed", "running"} for row in self.rows.values()):
            raise ValueError("Evaluate outstanding proposals before switching strategies")
        if chosen.id == self.strategy_id:
            raise ValueError("Strategy is already active")
        if not isinstance(args["reason"], str) or not args["reason"].strip():
            raise ValueError("Strategy selection requires a reason")
        self.strategy_id = chosen.id
        self.strategy_history.append(
            {
                "strategy_id": chosen.id,
                "features": chosen.identity,
                "reason": args["reason"],
                "after_candidate_count": len(self.candidates),
                "trials_used": self.runner.trials_used,
            }
        )
        return {
            "active_strategy_id": chosen.id,
            "active_strategy": chosen.identity,
            "strategy_history": copy.deepcopy(self.strategy_history),
        }

    def _propose(self, args):
        if self.strategy is None:
            raise ValueError("Choose a strategy before proposing")
        parent = args["parent_id"]
        self._candidate(parent, measured=True)
        pending = sum(row["status"] == "proposed" for row in self.rows.values())
        if self.runner.trials_used + pending >= self.budget.max_trials:
            raise ValueError("No unreserved evaluation budget remains for a new candidate")
        if (
            self.strategy.search.parent_selection == "coverage"
            and parent != self._frontier()["sampled_parent_id"]
        ):
            raise ValueError("Coverage parent must match the recorded weighted coverage draw")
        if parent not in self._eligible():
            raise ValueError("Parent is not in the accepted search population")
        self.diagnosis.require_parent(parent, args["diagnosis_id"])
        return self.mutation.propose(args)

    def _revise(self, args):
        source = args["candidate_id"]
        row = self._candidate(source)
        revision = self.owner.search_config.next_revision(source, row)
        if self.runner.trials_used >= self.budget.max_trials:
            raise ValueError("No evaluation budget remains for a revision")
        return self.mutation.revise(args, revision)

    def _acceptance_gate(self, name, acceptance, audit=None):
        """Hebe-owned revision requirement, independent of paired-score admission."""
        row = self.rows[name]
        needs_repair = bool(
            acceptance and acceptance.get("checks") and acceptance.get("requires_repair")
        ) or bool(
            audit
            and (
                audit.get("correct_to_incorrect", 0) or audit.get("counts", {}).get("unverified", 0)
            )
        )
        decision = self.owner.search_config.decide(
            unresolved=needs_repair, attempt=row.get("repair_attempt", 0)
        )
        row["hebe_acceptance"] = decision
        return copy.deepcopy(decision)

    def _evaluate(self, args):
        name = args["candidate_id"]
        row = self._candidate(name)
        if row["status"] != "proposed":
            raise ValueError(
                "Candidate already dispatched; do not retry or reuse as a new measurement"
            )
        if self.runner.trials_used >= self.budget.max_trials:
            raise ValueError("Trial budget is exhausted")
        feedback = self.acceptance.measure_candidate(args)
        name = args["candidate_id"]
        try:
            acceptance = self.acceptance.assess_repair(name, feedback)
            if acceptance is not None:
                feedback["repair_acceptance"] = acceptance
            if name != "baseline":
                feedback["hebe_acceptance"] = self._acceptance_gate(name, acceptance)
            return feedback
        except BaseException as exc:
            self.rows[name]["status"] = "failed"
            self.fatal = exc
            raise

    def _comparison(self, parent, candidate):
        before = self._candidate(parent, measured=True)
        after = self._candidate(candidate, measured=True)
        deltas = {
            task: after["per_task"][task] - score for task, score in before["per_task"].items()
        }
        return {
            "parent_id": parent,
            "candidate_id": candidate,
            "per_task_delta": deltas,
            "mean_delta": after["score"] - before["score"],
            "strictly_improved": sum(after["per_task"].values()) > sum(before["per_task"].values()),
        }

    def _compare(self, args):
        return self._comparison(args["parent_id"], args["candidate_id"])

    def _finish(self, args):
        self._candidate("baseline", measured=True)
        if len(self.evaluation_order) < 2:
            raise ValueError("No changed candidate has been independently evaluated")
        if any(row["status"] == "proposed" for row in self.rows.values()):
            raise ValueError("Evaluate outstanding proposals before finishing")
        eligible = self._eligible()
        name = args["candidate_id"]
        if name not in eligible:
            raise ValueError("Selected candidate is not accepted and fully evaluated")
        if eligible[name]["score"] < max(row["score"] for row in eligible.values()):
            raise ValueError("Selection must maximize the declared measured search objective")
        if not isinstance(args["reason"], str) or not args["reason"].strip():
            raise ValueError("Finish requires a reason")
        self.selected, self.reason = name, args["reason"]
        return {
            "selected": name,
            "status": "search_complete",
            "promotion": "not_yet_evaluated",
        }

    def controller_finish(self):
        raise RuntimeError("Controller termination is unavailable for this search protocol")

    def tools(self):
        definitions = (
            (
                "revise_candidate",
                "Repair a deferred artifact using measured failures. Retains original checks "
                "and comparison parent. Submit genuinely changed, allowlisted content: "
                "an artifact identical to any existing candidate is rejected, not remeasured. "
                "Evaluate the returned new candidate independently.",
                {
                    "candidate_id": _TEXT,
                    "files": {"type": "object", "additionalProperties": {"type": "string"}},
                    "rationale": _TEXT,
                },
                self._revise,
            ),
            (
                "read_state",
                "Read measured population, budget and deterministic coverage draw. "
                "Optional paths selects exact JSON values without the full population, e.g. "
                '[["pending"], ["budget"]]. All state remains accessible; omitted paths '
                "returns the complete existing state.",
                {},
                self._read_state,
            ),
            (
                "read_candidate",
                "Read only the candidate's allowlisted mutable files.",
                {"candidate_id": _TEXT},
                self.mutation.read_candidate,
            ),
            (
                "read_context",
                "Read explicitly authorized, immutable reference context. "
                "These files are not proposal targets or evaluation feedback.",
                {},
                lambda args: {"files": copy.deepcopy(self.owner.read_only_context)},
            ),
            (
                "read_evidence",
                "Read authorized training evidence, never promotion results.",
                {"candidate_id": _TEXT},
                self.diagnosis.read_evidence,
            ),
            (
                "record_diagnosis",
                "Save an evidence-backed finding and a falsifiable hypothesis.",
                {
                    "candidate_id": _TEXT,
                    "evidence_ids": {"type": "array", "items": _TEXT, "minItems": 1},
                    **{
                        key: _TEXT
                        for key in (
                            "finding",
                            "hypothesis",
                            "proposed_change",
                            "validation_plan",
                        )
                    },
                },
                self.diagnosis.record,
            ),
            (
                "read_repair_evidence",
                "Read one actual training observation for a diagnosed repair, including "
                "unsuccessful "
                "candidates. Never reads selection or held-out observations.",
                {
                    "candidate_id": _TEXT,
                    "occurrence_index": {"type": "integer", "minimum": 0},
                },
                self.diagnosis.read_repair_evidence,
            ),
            (
                "record_repair_checks",
                "Before proposing, declare observable repair/preservation expectations on "
                "diagnosed training outputs. Measurement returns check outcomes; search applies "
                "the configured revision/admission policy.",
                {
                    "diagnosis_id": _TEXT,
                    "checks": {
                        "type": "array",
                        "minItems": 1,
                        "items": _object(
                            {
                                "evidence_id": _TEXT,
                                "kind": {
                                    "type": "string",
                                    "enum": ["repair", "preserve"],
                                },
                                "path": {
                                    "type": "array",
                                    "items": _TEXT,
                                    "minItems": 1,
                                },
                                "expected": {},
                            }
                        ),
                    },
                },
                self.diagnosis.record_checks,
            ),
            (
                "propose_candidate",
                "Submit complete allowlisted file replacements against a measured parent.",
                {
                    "parent_id": _TEXT,
                    "files": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "rationale": _TEXT,
                    "diagnosis_id": _TEXT,
                },
                self._propose,
            ),
            (
                "evaluate_candidate",
                "Request independent execution on the fixed complete search envelope.",
                {"candidate_id": _TEXT},
                self._evaluate,
            ),
            (
                "compare_candidates",
                "Compare actual per-task measurements; this does not execute or promote.",
                {"parent_id": _TEXT, "candidate_id": _TEXT},
                self._compare,
            ),
        )
        if self.owner.termination_mode == "agent":
            definitions += (
                (
                    "finish",
                    "Select the best measured search candidate; Controller owns promotion.",
                    {"candidate_id": _TEXT, "reason": _TEXT},
                    self._finish,
                ),
            )
        if self.owner.features.diagnosis.component_targets and self.owner.component_map:
            definitions += (
                (
                    "record_diagnosis_targets",
                    "Bind a diagnosis to declared components before proposing. Explain any "
                    "indirect repair instead of claiming an unchanged component was edited.",
                    {
                        "diagnosis_id": _TEXT,
                        "component_ids": {"type": "array", "items": _TEXT, "minItems": 1},
                        "indirect_change_reason": {"type": "string"},
                    },
                    self.diagnosis.record_targets,
                ),
                (
                    "read_change_comparison",
                    "Read original-parent and candidate training inputs, intermediate responses "
                    "and final outputs for one repair or paired preservation occurrence. "
                    "Never reads selection/validation evidence or invokes models.",
                    {
                        "candidate_id": _TEXT,
                        "source": {"type": "string", "enum": ["repair", "preservation"]},
                        "occurrence_index": {"type": "integer", "minimum": 0},
                    },
                    self.diagnosis.read_change_comparison,
                ),
            )
        if len(self.owner.features.options) > 1:
            definitions += (
                (
                    "select_strategy",
                    "Select a caller-authorized feature combination for the next proposal; "
                    "retain the shared population and budget.",
                    {"strategy_id": _TEXT, "reason": _TEXT},
                    self._select_strategy,
                ),
            )
        return tuple(
            # The optional field preserves existing callers. Unexplained destructive
            # edits are still rejected when the caller binds actual text files.
            OptimizerTool(
                name,
                description,
                {
                    **_object(properties),
                    "properties": {
                        **properties,
                        **(
                            {
                                "paths": {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": {
                                        "type": "array",
                                        "minItems": 1,
                                        "items": {
                                            "anyOf": [
                                                {"type": "string"},
                                                {"type": "integer", "minimum": 0},
                                            ]
                                        },
                                    },
                                }
                            }
                            if name == "read_state"
                            else {}
                        ),
                        **(
                            {
                                "edit_justifications": {
                                    "type": "object",
                                    "properties": {
                                        path: EDIT_JUSTIFICATIONS_SCHEMA["additionalProperties"]
                                        for path in self.owner.edit_policy.text_files
                                    },
                                    "additionalProperties": False,
                                }
                            }
                            if name in {"propose_candidate", "revise_candidate"}
                            and self.owner.edit_policy.text_files
                            else {}
                        ),
                    },
                },
                self._guard(name, properties, handler),
                strict_arguments=name == "read_state",
            )
            for name, description, properties, handler in definitions
            if name != "record_repair_checks" or self.owner.features.acceptance.output_checks
        )

    def _guard(self, name, properties, handler):
        def call(arguments):
            if self.fatal is not None:
                raise RuntimeError("Session contains a failed controlled operation") from self.fatal
            if self.selected is not None:
                raise RuntimeError("Search is already complete")
            if self.calls >= self.owner.max_tool_calls:
                self.fatal = RuntimeError("Optimizer tool-call budget exhausted")
                raise self.fatal
            self.calls += 1
            event = {"kind": "tool_request", "name": name, "arguments": copy.deepcopy(arguments)}
            self.event_sink(event)
            self.events.append(event)
            try:
                optional = (
                    {"edit_justifications"}
                    if name in {"propose_candidate", "revise_candidate"}
                    else {"paths"}
                    if name == "read_state"
                    else set()
                )
                if (
                    not isinstance(arguments, dict)
                    or set(properties) - set(arguments)
                    or set(arguments) - set(properties) - optional
                ):
                    raise ValueError(f"{name} requires exactly: {', '.join(properties)}")
                if name in {
                    "begin_iteration",
                    "begin_parent_iteration",
                    "finish",
                    "propose_candidate",
                } and any(
                    row.get("hebe_acceptance", {}).get("status") == "repair_required"
                    for row in self.rows.values()
                ):
                    raise ValueError("Hebe requires revise_candidate before continuing search")
                result = handler(arguments)
            except (ValueError, TypeError, KeyError, CandidateValidationError) as exc:
                if self.fatal is not None:
                    raise
                result = {"status": "rejected", "error": str(exc)}
                if name in {"propose_candidate", "revise_candidate"}:
                    record = getattr(self.runner, "record_candidate_rejection", None)
                    if callable(record):
                        record(name, arguments, str(exc), self.calls)
            finally:
                if name not in {"read_state", "read_candidate", "read_evidence", "read_context"}:
                    record = getattr(self.runner, "record_candidate_state", None)
                    if callable(record):
                        for candidate_id, row in self.rows.items():
                            record(candidate_id, row)
            event = {"kind": "tool_result", "name": name, "result": copy.deepcopy(result)}
            self.event_sink(event)
            self.events.append(event)
            return copy.deepcopy(result)

        return call

    def record(self):
        record = {
            "candidates": self.rows,
            "diagnoses": self.diagnoses,
            "repair_observations": self.repair_observations,
            "diagnosis_observations": self.diagnosis_observations,
            "repair_parent_observations": self.repair_parent_observations,
            "feedback": self.feedback,
            "evaluation_order": self.evaluation_order,
            "selected": self.selected,
            "reason": self.reason,
            "events": self.events,
            "tool_calls": self.calls,
            "frontier": self._frontier(),
            "evaluation_unit": "complete-search-envelope",
        }
        if len(self.owner.features.options) > 1:
            record["strategy_history"] = copy.deepcopy(self.strategy_history)
        return record
