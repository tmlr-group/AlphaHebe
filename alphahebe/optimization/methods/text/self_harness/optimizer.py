"""Multi-round Self-Harness optimizer with two-split gating, memory, and compatible merging.

The caller supplies the upstream proposer and acceptance gate. Evaluation, artifact mutation,
lineage, and protected final promotion remain controller-owned.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from inspect import signature
from typing import Any

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.artifacts.structured import ConfigSelector
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch
from alphahebe.optimization.methods.text.self_harness.hooks import (
    compile_hook_state,
    initial_hook_state,
    merge_compatible_hooks,
)

PROMPT = ConfigSelector(("config", "system_prompt"))


def summarize_train_runtime_stats(training_repeats: list[list[dict[str, Any]]]) -> dict[str, Any]:
    rows = [example for repeat in training_repeats for example in repeat]
    if not rows:
        return {}
    walls = [
        float(row["wall_time_sec"])
        for row in rows
        if isinstance(row.get("wall_time_sec"), (int, float))
        and not isinstance(row.get("wall_time_sec"), bool)
    ]
    return {
        "total": len(rows),
        "timed_out": sum(1 for row in rows if row.get("timed_out")),
        "empty_patch": sum(1 for row in rows if row.get("empty_patch")),
        "avg_wall_s": round(sum(walls) / len(walls), 1) if walls else None,
    }


def format_prior_eval_observations(prior_observations: list[dict[str, Any]]) -> str:
    """Format strictly train-only history from earlier rounds for current_eval_observations.

    Never exposes selection/held-out task IDs or per-task held-out details.
    """
    if not prior_observations:
        return ""
    lines = [
        "Previously evaluated proposals from earlier rounds "
        "(do not repeat rejected mechanisms or duplicate prompt edits):"
    ]
    for row in prior_observations:
        proposal = row.get("proposal") or {}
        cid = row.get("candidate")
        pid = proposal.get("proposal_id")
        hook = proposal.get("exact_hook") or "build_system_prompt"
        mech = str(proposal.get("mechanism") or "")[:180]
        status = row.get("status")
        train_note = ""
        gate = row.get("gate") or {}
        tr = (gate.get("splits") or {}).get("train")
        if isinstance(tr, dict):
            train_note = (
                f"train={tr.get('candidate_average_pass_rate', 0.0) * 100:.2f}% "
                f"(delta={tr.get('delta', 0.0) * 100:+.2f}%)"
            )
        tstat = row.get("train_runtime_stats") or {}
        runtime_note = ""
        if tstat:
            runtime_note = (
                f", train_timeouts={tstat.get('timed_out')}, "
                f"train_empty_patches={tstat.get('empty_patch')}"
            )
        lines.append(
            f"- {cid} (`{pid}`, hook=`{hook}`): status=`{status}` "
            f"{train_note}{runtime_note} | mechanism: {mech}"
        )
    return "\n".join(lines)


class SelfHarnessOptimizer:
    method_id = "self_harness"

    def __init__(
        self,
        *,
        artifact_adapter: Any,
        proposer: Any,
        acceptance_gate: Callable[..., dict[str, Any]],
        feedback: Callable[[Any], dict[str, Any]],
        train_ids: list[str] | tuple[str, ...],
        selection_ids: list[str] | tuple[str, ...],
        rounds: int = 2,
        candidates_per_round: int = 4,
        repeats: int = 2,
        enable_merge: bool = True,
        journal: Any = None,
        diagnosis_builder: Callable[[int, list[list[dict[str, Any]]]], dict[str, Any]]
        | None = None,
        diagnosis_journal: Any = None,
    ) -> None:
        self.splits = {"train": tuple(train_ids), "selection": tuple(selection_ids)}
        for split, ids in self.splits.items():
            SearchBatch(split, ids)
            if len(set(ids)) != len(ids):
                raise ValueError("Search task IDs must be unique")
        if set(self.splits["train"]) & set(self.splits["selection"]):
            raise ValueError("Train and selection tasks must be disjoint")
        for name, value in (
            ("rounds", rounds),
            ("candidates_per_round", candidates_per_round),
            ("repeats", repeats),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(enable_merge) is not bool:
            raise TypeError("enable_merge must be a boolean")
        if artifact_adapter.policy.allowed_selectors != frozenset({PROMPT}):
            raise ValueError("Self-Harness currently edits only config.system_prompt")
        self.adapter = artifact_adapter
        self.proposer = proposer
        self.acceptance_gate = acceptance_gate
        self.feedback = feedback
        self.journal = journal
        self.diagnosis_builder = diagnosis_builder
        self.diagnosis_journal = diagnosis_journal
        self.rounds = rounds
        self.routes = candidates_per_round
        self.repeats = repeats
        self.enable_merge = enable_merge

    def _evaluate(self, candidate: Any, label: str, parent: str | None, run_trial: Any):
        result: dict[str, dict[str, list[dict[str, int]]]] = {
            "splits": {"train": [], "heldout": []}
        }
        training: list[list[dict[str, Any]]] = []
        digest = self.adapter.candidate_digest(candidate)
        first_label = f"{label}-train-r1"
        for split, ids in self.splits.items():
            for repeat in range(1, self.repeats + 1):
                trial = run_trial.run(
                    candidate,
                    candidate_id=f"{label}-{split}-r{repeat}",
                    parent_id=parent,
                    batch=SearchBatch(split, ids),
                )
                if trial.artifact_digest != digest:
                    raise ValueError("Search evidence artifact identity mismatch")
                scores = trial.diagnostics.get("scores", [])
                if len(scores) != len(ids) or any(
                    type(score) not in (int, float) or score not in (0, 1) for score in scores
                ):
                    raise ValueError("Self-Harness needs one official binary verdict per task")
                result["splits"]["heldout" if split == "selection" else "train"].append(
                    {"repeat": repeat, "passed": int(sum(scores)), "total": len(ids)}
                )
                if split == "train":
                    details = self.feedback(trial)
                    if details.get("batch") != {"split": split, "example_ids": ids}:
                        raise ValueError("Training projection differs from the executed batch")
                    training.append(deepcopy(details["examples"]))
        return result, training, first_label

    @staticmethod
    def _gate_rank(gate: dict[str, Any]) -> tuple[float, float]:
        rates = gate["splits"]
        return (
            float(rates["heldout"]["candidate_average_pass_rate"]),
            float(rates["train"]["candidate_average_pass_rate"]),
        )

    def _call_proposer(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        def _invoke() -> list[dict[str, Any]]:
            try:
                signature(self.proposer.propose).bind(**request)
            except TypeError:
                # Backward compatibility for minimal proposers without hook/observation kwargs.
                legacy = {
                    key: request[key]
                    for key in ("iteration", "system_prompt", "training", "candidate_count")
                }
                return self.proposer.propose(**legacy)
            return self.proposer.propose(**request)

        return self.journal.call(request, _invoke) if self.journal else _invoke()

    def optimize(self, incumbent: Any, *, budget: Any, run_trial: Any) -> WorkflowCandidateProposal:
        per_round_slots = self.routes + (1 if self.enable_merge else 0)
        required = (1 + self.rounds * per_round_slots) * 2 * self.repeats
        if budget.max_trials - run_trial.trials_used < required:
            raise ValueError(
                f"Self-Harness requires a worst-case budget of {required} split trials"
            )
        current = incumbent
        current_hooks = initial_hook_state(self.adapter.codec.read(current, PROMPT))
        parent = None
        measured, training, parent = self._evaluate(current, "baseline", parent, run_trial)
        baseline_measured = deepcopy(measured)
        observations: list[dict[str, Any]] = []
        round_diagnostics: list[dict[str, Any]] = []
        global_seen: set[str] = {self.adapter.candidate_digest(current)}

        for iteration in range(1, self.rounds + 1):
            diagnosis_brief: str | None = None
            if self.diagnosis_builder is not None:
                diag_req = {
                    "iteration": iteration,
                    "parent": parent,
                    "parent_digest": self.adapter.candidate_digest(current),
                    "train_scores": [[ex["score"] for ex in rep] for rep in training],
                }
                diag_meta = (
                    self.diagnosis_journal.call(
                        diag_req,
                        lambda it=iteration, tr=training: self.diagnosis_builder(it, tr),
                    )
                    if self.diagnosis_journal is not None
                    else self.diagnosis_builder(iteration, training)
                )
                diagnosis_brief = diag_meta["brief"]
                round_diagnostics.append(
                    {
                        "round": iteration,
                        "parent": parent,
                        "stats": diag_meta.get("stats"),
                        "cluster_count": diag_meta.get("cluster_count"),
                        "fallback_count": diag_meta.get("fallback_count"),
                    }
                )

            prior_obs_text = format_prior_eval_observations(observations)
            request: dict[str, Any] = {
                "iteration": iteration,
                "system_prompt": self.adapter.codec.read(current, PROMPT),
                "hooks": deepcopy(current_hooks),
                "training": training,
                "candidate_count": self.routes,
                "prior_observations_text": prior_obs_text,
            }
            if diagnosis_brief is not None:
                request["diagnosis_brief"] = diagnosis_brief

            proposals = self._call_proposer(request)
            if not isinstance(proposals, list) or len(proposals) != self.routes:
                raise ValueError("Proposer must return exactly the requested number of slots")

            eligible: list[
                tuple[tuple[float, float], Any, dict[str, str], dict, list, str, str]
            ] = []
            for index, proposal in enumerate(proposals, 1):
                label = f"round-{iteration}-candidate-{index}"
                row: dict[str, Any] = {
                    "round": iteration,
                    "candidate": label,
                    "parent": parent,
                    "proposal": proposal,
                }
                observations.append(row)
                if proposal.get("declined"):
                    row["status"] = "declined"
                    continue
                prompt = proposal.get("system_prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("Candidate system_prompt must be nonempty text")
                candidate = self.adapter.codec.replace(current, PROMPT, prompt)
                self.adapter.validate_candidate(current, candidate, self.adapter.policy)
                digest = self.adapter.candidate_digest(candidate)
                if digest in global_seen:
                    row["status"] = "duplicate"
                    continue
                global_seen.add(digest)
                report, traces, candidate_parent = self._evaluate(
                    candidate, label, parent, run_trial
                )
                gate = self.acceptance_gate(
                    baseline_result=measured,
                    candidate_result=report,
                    expected_repeats=self.repeats,
                )
                row.update(
                    status=gate["decision"],
                    gate=gate,
                    artifact_digest=digest,
                    train_runtime_stats=summarize_train_runtime_stats(traces),
                )
                if gate["accepted"]:
                    cand_hooks = (
                        dict(proposal["hooks"])
                        if isinstance(proposal.get("hooks"), dict)
                        else initial_hook_state(prompt)
                    )
                    eligible.append(
                        (
                            self._gate_rank(gate),
                            candidate,
                            cand_hooks,
                            report,
                            traces,
                            candidate_parent,
                            label,
                        )
                    )

            if len(eligible) == 1:
                _, current, current_hooks, measured, training, parent, _ = eligible[0]
            elif len(eligible) >= 2:
                best_single = max(eligible, key=lambda item: item[0])
                promoted_merged = False
                if self.enable_merge:
                    merged_spec = merge_compatible_hooks(
                        current_hooks,
                        [(item[0], item[2], item[6]) for item in eligible],
                    )
                    if merged_spec is not None:
                        merged_hooks, merged_labels = merged_spec
                        merged_prompt = compile_hook_state(merged_hooks)
                        merged_cand = self.adapter.codec.replace(current, PROMPT, merged_prompt)
                        merged_digest = self.adapter.candidate_digest(merged_cand)
                        if merged_digest not in global_seen:
                            global_seen.add(merged_digest)
                            mlabel = f"round-{iteration}-merged"
                            mreport, mtraces, mparent = self._evaluate(
                                merged_cand, mlabel, parent, run_trial
                            )
                            mgate = self.acceptance_gate(
                                baseline_result=measured,
                                candidate_result=mreport,
                                expected_repeats=self.repeats,
                            )
                            observations.append(
                                {
                                    "round": iteration,
                                    "candidate": mlabel,
                                    "parent": parent,
                                    "proposal": {
                                        "proposal_id": f"merged_round_{iteration}",
                                        "exact_hook": "merged",
                                        "merged_candidates": merged_labels,
                                        "mechanism": (
                                            "Compatible hook merge of " + ", ".join(merged_labels)
                                        ),
                                        "hooks": merged_hooks,
                                        "system_prompt": merged_prompt,
                                    },
                                    "status": mgate["decision"],
                                    "gate": mgate,
                                    "artifact_digest": merged_digest,
                                    "train_runtime_stats": summarize_train_runtime_stats(mtraces),
                                }
                            )
                            if mgate["accepted"] and self._gate_rank(mgate) >= best_single[0]:
                                current, current_hooks, measured, training, parent = (
                                    merged_cand,
                                    merged_hooks,
                                    mreport,
                                    mtraces,
                                    mparent,
                                )
                                promoted_merged = True
                if not promoted_merged:
                    _, current, current_hooks, measured, training, parent, _ = best_single

        if self.diagnosis_journal is not None:
            self.diagnosis_journal.finish()
        if self.journal is not None:
            self.journal.finish()
        return WorkflowCandidateProposal(
            self.method_id,
            self.adapter.candidate_digest(incumbent),
            current,
            mutation_record={
                "selected": parent,
                "surface": "config.system_prompt",
                "hooks": current_hooks,
            },
            search_record={
                "recipe": "self-harness-aligned.v2",
                "selected": parent,
                "selected_hooks": current_hooks,
                "baseline_result": baseline_measured,
                "round_diagnostics": round_diagnostics,
                "observations": observations,
                "proposer": getattr(self.proposer, "identity", None),
                "repeats": self.repeats,
                "rounds": self.rounds,
                "candidates_per_round": self.routes,
                "enable_merge": self.enable_merge,
                "selection_is_search_owned": True,
            },
        )
