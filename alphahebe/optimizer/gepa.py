"""Pi tools for the classic GEPA protocol, using pinned upstream strategy helpers.

Pi owns reflection and issues each search step. This module enforces minibatch
pairing, component selection, admission and merge semantics; it does not run the
native optimizer loop. The optional GEPA extra supplies the upstream policies.
"""

import copy
import random
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

from alphahebe._internal.json_file import digest
from alphahebe.evidence.repair import assess_checks, compare_training_outputs
from alphahebe.methods.gepa.provenance import PIN as GEPA_REVISION
from alphahebe.optimizer.contracts import OptimizerTool
from alphahebe.optimizer.workflow import _finite, _object, _ToolState
from alphahebe.search.batches import SearchBatch


@dataclass(frozen=True)
class GEPASearchConfig:
    train_ids: tuple[str, ...]
    selection_ids: tuple[str, ...]
    reflection_minibatch_size: int = 3
    module_selector: str = "round_robin"
    use_merge: bool = True
    max_merge_invocations: int = 5
    merge_val_overlap_floor: int = 5
    perfect_score: float | None = None
    skip_perfect_score: bool = False
    max_iterations: int | None = None
    reflection_evidence_page_size: int | None = None
    preservation_batch_size: int = 0

    def __post_init__(self):
        if type(self.preservation_batch_size) is not int or self.preservation_batch_size < 0:
            raise ValueError("preservation_batch_size must be a nonnegative integer")
        if self.max_iterations is not None and (
            type(self.max_iterations) is not int or self.max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer or None")
        if self.reflection_evidence_page_size is not None and (
            type(self.reflection_evidence_page_size) is not int
            or self.reflection_evidence_page_size < 1
        ):
            raise ValueError("reflection_evidence_page_size must be a positive integer or None")
        for name in ("train_ids", "selection_ids"):
            values = getattr(self, name)
            if (
                not isinstance(values, tuple)
                or not values
                or len(set(values)) != len(values)
                or any(not isinstance(x, str) or not x for x in values)
            ):
                raise ValueError(f"{name} must be a nonempty tuple of unique example IDs")
        for name in (
            "reflection_minibatch_size",
            "max_merge_invocations",
            "merge_val_overlap_floor",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.module_selector not in {"round_robin", "all"}:
            raise ValueError("module_selector must be round_robin or all")
        if type(self.use_merge) is not bool or type(self.skip_perfect_score) is not bool:
            raise TypeError("GEPA switches must be booleans")
        if self.perfect_score is not None:
            _finite(self.perfect_score, "perfect_score")
        if self.skip_perfect_score and self.perfect_score is None:
            raise ValueError("skip_perfect_score requires perfect_score")


def native_helpers():
    try:
        from gepa.gepa_utils import (
            find_dominator_programs,
            select_program_candidate_from_pareto_front,
        )
        from gepa.proposer.merge import (
            MergeProposer,
            sample_and_attempt_merge_programs_by_common_predictors,
        )
        from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
    except ImportError as exc:
        raise ImportError("GEPA Skill alignment requires the pinned alphahebe[gepa] extra") from exc
    return SimpleNamespace(
        frontier=find_dominator_programs,
        select=select_program_candidate_from_pareto_front,
        merge=sample_and_attempt_merge_programs_by_common_predictors,
        merge_type=MergeProposer,
        sampler=EpochShuffledBatchSampler,
    )


class GEPAToolState(_ToolState):
    def __init__(self, owner, incumbent, budget, runner):
        super().__init__(owner, incumbent, budget, runner)
        self.config = owner.gepa_config
        self.native = None if owner.method == "meta-harness" else native_helpers()
        self.rng = random.Random(owner.seed)
        self.sampler = (
            self.native.sampler(self.config.reflection_minibatch_size, self.rng)
            if self.native is not None
            else None
        )
        self.iteration = -1
        self.pending = None
        self.accepted = []
        self.components = list(owner.adapter.files(incumbent))
        self.component_cursor = {"baseline": 0}
        self.measurements = []
        self.iterations = []
        self.merges_performed = ([], [])
        self.merges_due = 0
        self.merges_tested = 0
        self.last_improved = False
        self.termination_reason = None
        self.preservation_observations = {}
        self.rows["baseline"]["parents"] = []

    def _eligible(self):
        return {name: self.rows[name] for name in self.accepted}

    def _population(self):
        rows = self._eligible()
        scores = [self.owner.scoring_config.utility(rows[name]["score"]) for name in self.accepted]
        front = {}
        for task in self.config.selection_ids:
            best = max(
                (self.owner.scoring_config.utility(r["per_task"][task]) for r in rows.values()),
                default=None,
            )
            front[task] = {
                i
                for i, name in enumerate(self.accepted)
                if self.owner.scoring_config.utility(rows[name]["per_task"][task]) == best
            }
        return front, scores

    def _frontier(self):
        if not self.accepted:
            return {"members": [], "sampled_parent_id": None}
        front, scores = self._population()
        return {
            "members": [
                self.accepted[i]
                for i in (
                    self.native.frontier(front, scores)
                    if self.native is not None
                    else sorted(set().union(*front.values()))
                )
            ],
            "sampled_parent_id": self.pending["parent"] if self.pending else None,
        }

    def _state(self, args):
        result = super()._state(args)
        result.update(
            evaluation_unit="ordered-search-batch",
            gepa=asdict(self.config),
            pending=copy.deepcopy(self.pending),
            iteration=self.iteration,
            metric_calls=sum(len(m["batch"]["example_ids"]) for m in self.measurements),
            preservation_feedback={
                name: copy.deepcopy(row["preservation_audit"])
                for name, row in self.rows.items()
                if "preservation_audit" in row
            },
        )
        return result

    def _measure(self, name, split, ids, phase):
        batch = SearchBatch(split, tuple(ids))
        label = f"measurement-{len(self.measurements):06d}"
        parent = self.rows[name].get("parent")
        parent_label = self.rows[parent].get("measurement_label") if parent else None
        try:
            measured = self.runner.run(
                self.candidates[name],
                candidate_id=label,
                parent_id=parent_label,
                timeout_s=self.owner.trial_timeout_s,
                batch=batch,
            )
            # A projector can mutate nested diagnostic lists in place. Snapshot
            # evaluator-owned observations before calling that extension point.
            canonical = copy.deepcopy(dict(measured.diagnostics))
            projected = (
                self.owner.feedback(measured) if self.owner.feedback else dict(measured.diagnostics)
            )
            if measured.artifact_digest != self.rows[name]["artifact_digest"]:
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
            self.measurements.append(
                {
                    "name": name,
                    "label": label,
                    "parent_label": parent_label,
                    "batch": asdict(batch),
                    "phase": phase,
                    "feedback": copy.deepcopy(projected),
                }
            )
            self.rows[name]["measurement_label"] = label
            return projected
        except BaseException as exc:
            self.fatal = exc
            raise

    def _full(self, name):
        evidence = self._measure(name, "selection", self.config.selection_ids, "selection")
        self.rows[name].update(
            status="evaluated",
            score=evidence["score"],
            per_task=dict(zip(self.config.selection_ids, evidence["scores"], strict=True)),
        )
        self.accepted.append(name)
        self.evaluation_order.append(name)
        return evidence

    def _begin(self, args):
        if (
            not self.accepted
            or self.pending
            or any(r["status"] == "proposed" for r in self.rows.values())
        ):
            raise ValueError("Evaluate the baseline/outstanding candidate before beginning a step")
        if self.active_method is None:
            raise ValueError("Select a method first")
        if (
            self.config.max_iterations is not None
            and self.iteration + 1 >= self.config.max_iterations
        ):
            self.termination_reason = "max_iterations"
            return {"status": "budget_exhausted", "reason": "max_iterations"}
        chosen_parent = args.get("parent_id")
        if self.active_method == "meta-harness":
            if chosen_parent not in self.accepted:
                raise ValueError("Use begin_meta_iteration with an admitted parent")
        elif chosen_parent is not None:
            raise ValueError("GEPA selects its parent; use begin_iteration")
        # Reserve enough batch calls for parent, proposal and selection. Merge
        # needs only two, but this conservative check precedes the random draw.
        reserved = 3 + (2 if self.config.preservation_batch_size else 0)
        reserved += self.owner.max_repair_attempts * (
            1 + (2 if self.config.preservation_batch_size else 0)
        )
        if self.budget.max_trials - self.runner.trials_used < reserved:
            self.termination_reason = "trial_budget"
            return {"status": "budget_exhausted", "reason": "trial_budget"}
        self.iteration += 1
        if (
            self.active_method == "gepa"
            and self.config.use_merge
            and self.last_improved
            and self.merges_due
            and self.merges_tested < self.config.max_merge_invocations
        ):
            self.last_improved = False
            merge = self._merge_step()
            if merge is not None:
                return merge
        self.last_improved = False
        front, scores = self._population()
        index = (
            self.native.select(front, scores, self.rng)
            if self.active_method == "gepa"
            else self.accepted.index(chosen_parent)
        )
        parent = self.accepted[index]
        if self.sampler is None:
            # Meta-Harness chooses its parent explicitly; this sampler only binds
            # a deterministic, ordered training batch and needs no GEPA backend.
            ids = list(self.config.train_ids)
            random.Random(f"{self.owner.seed}:meta-batch:{self.iteration}").shuffle(ids)
            size = self.config.reflection_minibatch_size
            ids = (ids * ((size + len(ids) - 1) // len(ids)))[:size]
        else:
            ids = self.sampler.next_minibatch_ids(
                _IDs(self.config.train_ids), SimpleNamespace(i=self.iteration)
            )
        evidence = self._measure(parent, "train", ids, "reflection")
        self.feedback[parent] = evidence
        if self.config.skip_perfect_score and all(
            self.owner.scoring_config.utility(x)
            >= self.owner.scoring_config.utility(self.config.perfect_score)
            for x in evidence["scores"]
        ):
            self.iterations.append(
                {
                    "iteration": self.iteration,
                    "kind": "perfect",
                    "parent": parent,
                    "batch": ids,
                }
            )
            return {"status": "perfect_batch", "parent": parent}
        cursor = self.component_cursor[parent]
        components = (
            self.components
            if self.config.module_selector == "all" or self.active_method == "meta-harness"
            else [self.components[cursor]]
        )
        if self.config.module_selector == "round_robin":
            self.component_cursor[parent] = (cursor + 1) % len(self.components)
        self.pending = {
            "iteration": self.iteration,
            "kind": "reflection",
            "parent": parent,
            "parents": [parent],
            "batch": ids,
            "split": "train",
            "components": components,
            "before": [sum(evidence["scores"])],
            "method": self.active_method,
        }
        extra_ids = [task for task in self.config.train_ids if task not in set(ids)]
        random.Random(f"{self.owner.seed}:preservation:{self.iteration}").shuffle(extra_ids)
        self.pending["preservation_ids"] = extra_ids[: self.config.preservation_batch_size]
        return {
            **copy.deepcopy(self.pending),
            "evidence": self._reflection_view(evidence),
        }

    def _audit_preservation(self, name, step):
        ids = step.get("preservation_ids", [])
        if not ids:
            result = {
                "status": "not_run",
                "reason": "Disabled or no extra training tasks",
            }
        else:
            if self.owner.search_config.strategy == "sequential-repair":
                if "preservation_parent_evidence" not in step:
                    step["preservation_parent_evidence"] = self._measure(
                        step["parent"], "train", ids, "preservation_parent"
                    )
                before = step["preservation_parent_evidence"]
            else:
                before = self._measure(step["parent"], "train", ids, "preservation_parent")
            after = self._measure(name, "train", ids, "preservation_candidate")
            observations = compare_training_outputs(before, after)
            if self.owner.scoring_config.quality_direction == "minimize":
                for observation in observations:
                    if observation["status"] in {"better", "worse"}:
                        observation["status"] = (
                            "better" if observation["status"] == "worse" else "worse"
                        )
            self.preservation_observations[name] = observations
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
        if self.owner.search_config.strategy == "sequential-repair":
            result["next_action"] = (
                "Inspect measured extra-task feedback against the frozen original parent."
                + self.owner.scoring_config.guidance
            )
        self.rows[name]["preservation_audit"] = copy.deepcopy(result)
        return result

    def _preservation_evidence(self, args):
        observations = self.preservation_observations.get(args["candidate_id"], [])
        index = args["occurrence_index"]
        if type(index) is not int or not 0 <= index < len(observations):
            raise ValueError("Unknown preservation observation index")
        return copy.deepcopy(observations[index])

    def _reflection_view(self, evidence):
        if self.config.reflection_evidence_page_size is None:
            return copy.deepcopy(evidence)
        examples = evidence["examples"]
        return {
            key: copy.deepcopy(value) for key, value in evidence.items() if key != "examples"
        } | {
            "example_count": len(examples),
            "example_summaries": [
                copy.deepcopy(row.get("summary", {"task_id": row["task_id"]})) for row in examples
            ],
            "detail_access": "read_evidence_page",
            "page_size": self.config.reflection_evidence_page_size,
        }

    def _evidence_page(self, args):
        if (
            not self.pending
            or self.pending["kind"] != "reflection"
            or args["candidate_id"] != self.pending["parent"]
        ):
            raise ValueError("Read pages only for the current reflection parent")
        if self.config.reflection_evidence_page_size is None:
            raise ValueError("Evidence paging is not configured")
        examples = self.feedback[args["candidate_id"]]["examples"]
        start = args["start"]
        if type(start) is not int or start < 0 or start >= len(examples):
            raise ValueError("start must identify an available evidence example")
        end = min(start + self.config.reflection_evidence_page_size, len(examples))
        return {
            "candidate_id": args["candidate_id"],
            "start": start,
            "end": end,
            "next_start": end if end < len(examples) else None,
            "examples": copy.deepcopy(examples[start:end]),
        }

    def _merge_step(self):
        front, scores = self._population()
        indexes = {name: i for i, name in enumerate(self.accepted)}
        parents = [
            [indexes[p] for p in self.rows[name]["parents"]] or [None] for name in self.accepted
        ]
        merged = self.native.merge(
            scores,
            self.rng,
            self.native.frontier(front, scores),
            self.merges_performed,
            [self.rows[name]["files"] for name in self.accepted],
            parents,
            has_val_support_overlap=lambda i, j: (
                len(self.config.selection_ids) >= self.config.merge_val_overlap_floor
            ),
        )
        if merged is None:
            return None
        files, first, second, ancestor = merged
        self.merges_performed[0].append((first, second, ancestor))
        p1, p2 = self.accepted[first], self.accepted[second]
        # Reuse the native subsampling rule; it only requires this RNG.
        selector = SimpleNamespace(rng=self.rng)
        ids = self.native.merge_type.select_eval_subsample_for_merged_program(
            selector, self.rows[p1]["per_task"], self.rows[p2]["per_task"]
        )
        self.pending = {
            "iteration": self.iteration,
            "kind": "merge",
            "parent": p1,
            "parents": [p1, p2],
            "ancestor": self.accepted[ancestor],
            "batch": ids,
            "split": "selection",
            "method": "gepa",
            "before": [sum(self.rows[p]["per_task"][x] for x in ids) for p in (p1, p2)],
        }
        candidate = (
            self.candidates[p1]
            if files == self.rows[p1]["files"]
            else self.owner.adapter.rebuild(self.candidates[p1], files)
        )
        name = self._store(p1, candidate, "Native system-aware component merge", None)
        return {**copy.deepcopy(self.pending), "candidate_id": name}

    def _store(self, parent, candidate, rationale, diagnosis_id):
        name = f"candidate-{len(self.candidates):04d}"
        self.candidates[name] = candidate
        self.rows[name] = {
            "parent": parent,
            "parents": list(self.pending["parents"]),
            "status": "proposed",
            "artifact_digest": self.owner.adapter.candidate_digest(candidate),
            "files": self.owner.adapter.files(candidate),
            "rationale": rationale,
            "diagnosis_id": diagnosis_id,
            "method": self.active_method,
            "proposal_kind": self.pending["kind"],
        }
        self.pending["candidate_id"] = name
        self.component_cursor[name] = max(self.component_cursor[p] for p in self.pending["parents"])
        return name

    def _propose(self, args):
        if (
            not self.pending
            or self.pending["kind"] != "reflection"
            or "candidate_id" in self.pending
        ):
            raise ValueError("begin_iteration must provide an unfinished reflection step")
        if args["parent_id"] != self.pending["parent"]:
            raise ValueError("Proposal must use the sampled parent")
        diagnosis = self.diagnoses.get(args["diagnosis_id"])
        if (
            diagnosis is None
            or diagnosis["candidate_id"] != args["parent_id"]
            or diagnosis.get("iteration") != self.iteration
        ):
            raise ValueError("Proposal needs a diagnosis from this exact reflection batch")
        if (
            self.owner.search_config.strategy == "sequential-repair"
            and (self.owner.scoring_config.repair_weight or not self.owner.explicit_scoring)
            and not any(check["kind"] == "repair" for check in diagnosis.get("repair_checks", []))
        ):
            raise ValueError("Declare repair checks before proposing for composite search")
        files = args["files"]
        original = self.rows[args["parent_id"]]["files"]
        if not isinstance(files, dict) or set(files) != set(original):
            raise ValueError("Keep the exact component mapping")
        if any(files[k] != original[k] for k in original if k not in self.pending["components"]):
            raise ValueError("Mutation changed an unselected component")
        if not isinstance(args["rationale"], str) or not args["rationale"].strip():
            raise ValueError("Proposal requires a rationale")
        candidate = (
            self.candidates[args["parent_id"]]
            if files == original
            else self.owner.adapter.rebuild(self.candidates[args["parent_id"]], files)
        )
        actual_files = self.owner.adapter.files(candidate)
        alignment = self._alignment(args["diagnosis_id"], args["parent_id"], actual_files)
        text_edits = self._edit_audit(args["parent_id"], actual_files, args, args["diagnosis_id"])
        name = self._store(args["parent_id"], candidate, args["rationale"], args["diagnosis_id"])
        self.rows[name]["diagnosis_alignment"] = alignment
        self.rows[name]["edit_audit"] = text_edits
        return {
            "candidate_id": name,
            "artifact_digest": self.rows[name]["artifact_digest"],
        }

    def _diagnose(self, args):
        if (
            not self.pending
            or self.pending["kind"] != "reflection"
            or args["candidate_id"] != self.pending["parent"]
        ):
            raise ValueError("Diagnose the current reflection parent")
        result = super()._diagnose(args)
        self.diagnoses[result["diagnosis_id"]]["iteration"] = self.iteration
        return result

    def _store_revision(self, source, candidate, rationale):
        if not self.pending or self.pending.get("candidate_id") != source:
            raise ValueError("Revision must belong to the outstanding comparison")
        files = self.owner.adapter.files(candidate)
        original = self.rows[self.pending["parent"]]["files"]
        if set(files) != set(original) or any(
            files[k] != original[k] for k in original if k not in self.pending["components"]
        ):
            raise ValueError("Revision changed an unselected component")
        return self._store(
            self.pending["parent"], candidate, rationale, self.rows[source]["diagnosis_id"]
        )

    def _evidence(self, args):
        if (
            not self.pending
            or self.pending["kind"] != "reflection"
            or args["candidate_id"] != self.pending["parent"]
        ):
            raise ValueError("begin_iteration exposes only the current authorized reflection batch")
        evidence = super()._evidence(args)
        return self._reflection_view(evidence)

    def _evaluate(self, args):
        name = args["candidate_id"]
        if name == "baseline" and not self.accepted:
            return self._full(name)
        if not self.pending or self.pending.get("candidate_id") != name:
            raise ValueError("Evaluate the outstanding step's candidate exactly once")
        step = self.pending
        evidence = self._measure(name, step["split"], step["batch"], "paired_comparison")
        after = sum(evidence["scores"])
        direction = 1 if self.owner.scoring_config.quality_direction == "maximize" else -1
        before = max(step["before"], key=lambda value: direction * value)
        admitted = (
            direction * after >= direction * before
            if step["kind"] == "merge"
            else direction * after > direction * before
        )
        if step["method"] == "meta-harness":
            admitted = True
        row = self.rows[name]
        row["admission"] = {"before": step["before"], "after": after, "accepted": admitted}
        # Only the paired training observation can accept a diagnostic promise.
        # Selection/merge scores must never expose held-out examples to this step.
        acceptance = self._assess_repair(name, evidence) if step["split"] == "train" else None
        audit = self._audit_preservation(name, step) if step["split"] == "train" else None
        gate = self._acceptance_gate(name, acceptance, audit)
        if self.owner.search_config.strategy == "sequential-repair":
            return self._evaluate_revision_chain(name, evidence, acceptance, audit, admitted)
        if gate["status"] == "repair_required":
            row["status"] = "repair_required"
            row["admission"].update(accepted=False, method_would_accept=admitted)
            return {
                "candidate_id": name,
                "status": "repair_required",
                "admission": copy.deepcopy(row["admission"]),
                "hebe_acceptance": gate,
                "repair_acceptance": acceptance,
                "preservation_audit": audit,
            }
        if gate["status"] == "rejected":
            row["admission"].update(accepted=False, method_would_accept=admitted)
            admitted = False
        if admitted:
            self._full(name)
            self.last_improved = step["kind"] == "reflection"
            if step["kind"] == "merge":
                self.merges_due -= 1
                self.merges_tested += 1
            elif self.config.use_merge and self.merges_tested < self.config.max_merge_invocations:
                self.merges_due += 1
        else:
            row["status"] = "rejected"
        self.iterations.append({**copy.deepcopy(step), "admission": row["admission"]})
        self.pending = None
        return {
            "candidate_id": name,
            "status": row["status"],
            "admission": row["admission"],
            "selection_score": row.get("score"),
            "hebe_acceptance": gate,
            **({"repair_acceptance": acceptance} if acceptance is not None else {}),
            **({"preservation_audit": audit} if audit is not None else {}),
        }

    def _evaluate_revision_chain(self, name, evidence, acceptance, audit, method_admitted):
        config = self.owner.search_config
        row, step = self.rows[name], self.pending
        scoring = self.owner.scoring_config if self.owner.explicit_scoring else config
        row["search_score"] = scoring.score(evidence["score"], acceptance, audit)
        if "parent_search_score" not in step:
            parent_evidence = self.feedback[step["parent"]]
            checks = self.diagnoses[row["diagnosis_id"]].get("repair_checks", [])
            step["parent_search_score"] = scoring.score(
                parent_evidence["score"],
                assess_checks(checks, parent_evidence),
                audit,
                reference=True,
            )
        row["admission"]["method_would_accept"] = method_admitted
        gate = row["hebe_acceptance"]
        if gate["status"] == "repair_required":
            row["status"] = "repair_required"
            row["admission"]["accepted"] = False
            return {
                "candidate_id": name,
                "status": "repair_required",
                "admission": copy.deepcopy(row["admission"]),
                "hebe_acceptance": gate,
                "repair_acceptance": acceptance,
                "preservation_audit": audit,
                "search_score": row["search_score"],
            }
        parent = step["parent"]
        parent_score = step["parent_search_score"]
        result = config.select(self.rows, name, parent, parent_score)
        chosen = result["selected"]
        for candidate_id in result["candidates"]:
            candidate_row = self.rows[candidate_id]
            candidate_row["status"] = "rejected"
            candidate_row["hebe_acceptance"]["status"] = "released"
            candidate_row["admission"]["accepted"] = False
        if result["accepted"]:
            self.rows[chosen]["admission"].update(
                accepted=True,
                criterion="revision-composite",
                composite_before=result["before"],
                composite_after=result["after"],
            )
            self._full(chosen)
            self.last_improved = True
        self.iterations.append({**copy.deepcopy(step), "admission": copy.deepcopy(result)})
        self.pending = None
        row["search_selection"] = copy.deepcopy(result)
        return {
            "candidate_id": name,
            "status": row["status"],
            "admission": copy.deepcopy(row["admission"]),
            "hebe_acceptance": gate,
            "repair_acceptance": acceptance,
            "preservation_audit": audit,
            "search_score": row["search_score"],
            "search_selection": result,
            "selection_score": self.rows[chosen].get("score"),
        }

    def _compare(self, args):
        row = self.rows.get(args["candidate_id"], {})
        if row.get("parent") != args["parent_id"] or "admission" not in row:
            raise ValueError("No paired comparison for these candidates")
        return copy.deepcopy(row["admission"])

    def _select_method(self, args):
        if self.pending:
            source = self.pending.get("candidate_id")
            if (
                self.pending["kind"] != "reflection"
                or self.rows.get(source, {}).get("status") != "repair_required"
            ):
                raise ValueError("Evaluate the outstanding candidate before switching methods")
            # Switch only at a measured repair boundary. Keep the comparison
            # anchor, sampled tasks, declarations and component scope intact.
            result = super()._select_method(args)
            self.pending["method"] = self.active_method
            return result
        return super()._select_method(args)

    def _finish(self, args):
        if self.pending:
            raise ValueError("Complete the current iteration before finishing")
        if not any(m["phase"] == "paired_comparison" for m in self.measurements) and not any(
            step["kind"] == "perfect" for step in self.iterations
        ):
            raise ValueError("No changed candidate has been independently evaluated")
        # The base finish check counts full evaluations; rejected candidates must
        # still permit an honest baseline result after a measured attempt.
        name = args["candidate_id"]
        if name not in self.accepted or self.owner.scoring_config.utility(
            self.rows[name]["score"]
        ) < max(self.owner.scoring_config.utility(self.rows[n]["score"]) for n in self.accepted):
            raise ValueError("Finish requires the best selection-set candidate")
        if not isinstance(args["reason"], str) or not args["reason"].strip():
            raise ValueError("Finish requires a reason")
        self.selected, self.reason = name, args["reason"]
        return {
            "selected": name,
            "status": "search_complete",
            "promotion": "not_yet_evaluated",
        }

    def controller_finish(self):
        if self.pending:
            raise RuntimeError("Optimizer stopped with an unfinished iteration")
        if self.termination_reason is None:
            raise RuntimeError("Optimizer stopped before controller termination")
        if not any(m["phase"] == "paired_comparison" for m in self.measurements) and not any(
            step["kind"] == "perfect" for step in self.iterations
        ):
            raise RuntimeError("No changed candidate has been independently evaluated")
        if not self.accepted:
            raise RuntimeError("No eligible fully evaluated candidate")
        order = {name: index for index, name in enumerate(self.accepted)}
        name = max(
            self.accepted,
            key=lambda item: (
                self.owner.scoring_config.utility(self.rows[item]["score"]),
                -order[item],
            ),
        )
        self.selected = name
        self.reason = f"controller_termination:{self.termination_reason}"
        return {
            "selected": name,
            "status": "search_complete",
            "promotion": "not_yet_evaluated",
        }

    def tools(self):
        descriptions = {
            "evaluate_candidate": "Evaluate baseline selection or the pending paired batch; "
            "admitted candidates also receive full selection evaluation.",
            "read_evidence": "Read only the current reflection parent's training batch evidence.",
            "compare_candidates": "Read the recorded paired admission result; no new execution.",
        }
        tools = (
            *(
                replace(t, description=descriptions.get(t.name, t.description))
                for t in super().tools()
            ),
            OptimizerTool(
                "begin_iteration",
                "Begin a native GEPA mutation or scheduled merge; execute the parent minibatch.",
                _object({}),
                self._guard("begin_iteration", {}, self._begin),
            ),
            OptimizerTool(
                "begin_meta_iteration",
                "When Meta-Harness is active, inspect a chosen parent on a training batch.",
                _object({"parent_id": {"type": "string"}}),
                self._guard("begin_meta_iteration", {"parent_id": {}}, self._begin),
            ),
        )
        tools += (
            OptimizerTool(
                "read_preservation_evidence",
                "Read paired before/after outputs on extra authorized training tasks; "
                "never reads selection or validation evidence and does not rerun execution.",
                _object(
                    {
                        "candidate_id": {"type": "string"},
                        "occurrence_index": {"type": "integer"},
                    }
                ),
                self._guard(
                    "read_preservation_evidence",
                    {"candidate_id": {}, "occurrence_index": {}},
                    self._preservation_evidence,
                ),
            ),
        )
        if self.config.reflection_evidence_page_size is not None:
            tools += (
                OptimizerTool(
                    "read_evidence_page",
                    "Read one bounded page of full training evidence for the current "
                    "reflection batch.",
                    _object(
                        {
                            "candidate_id": {"type": "string"},
                            "start": {"type": "integer"},
                        }
                    ),
                    self._guard(
                        "read_evidence_page",
                        {"candidate_id": {}, "start": {}},
                        self._evidence_page,
                    ),
                ),
            )
        return tools

    def record(self):
        return {
            **super().record(),
            "evaluation_unit": "ordered-search-batch",
            "measurements": self.measurements,
            "iterations": self.iterations,
            "accepted": self.accepted,
            "termination_reason": self.termination_reason,
            "gepa_reference": GEPA_REVISION,
            "gepa_config": asdict(self.config),
            "preservation_observations": self.preservation_observations,
        }


class _IDs:
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def all_ids(self):
        return self.ids
