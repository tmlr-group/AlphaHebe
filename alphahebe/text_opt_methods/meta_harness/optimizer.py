"""Training-population search adapted from Stanford's basic Meta-Harness loop.

    upstream: stanford-iris-lab/meta-harness@44b9942127847f7421db70d8c7e48407f09a3c70

No proposer-memory treatment, forced subagents, or baseline-only parent policy.
The controller retains evaluation, mutation and promotion authority.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.evidence.search import SearchNoSubmission
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.text_opt_methods.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
    ProposalRequest,
)


class MetaHarnessOptimizer:
    method_id = "meta_harness"

    def __init__(
        self,
        *,
        artifact_adapter,
        proposer,
        objective: str,
        iterations: int = 1,
        journal: SearchJournal | None = None,
        feedback=None,
    ):
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be nonempty")
        self.adapter, self.proposer = artifact_adapter, proposer
        self.objective, self.iterations = objective, iterations
        self.journal, self.feedback = journal, feedback

    def optimize(self, incumbent, *, budget, run_trial):
        if budget.max_trials - run_trial.trials_used < self.iterations + 1:
            raise ValueError("Meta-Harness budget must cover baseline plus every iteration")
        candidates = {"baseline": incumbent}
        observations = []
        frontier = {}
        best = "baseline"
        best_score = None

        def evaluate(name, candidate, parent, rationale=None):
            nonlocal best, best_score
            evidence = run_trial.run(candidate, candidate_id=name, parent_id=parent)
            if evidence.artifact_digest != self.adapter.candidate_digest(candidate):
                raise ValueError("Training feedback artifact identity mismatch")
            details = self.feedback(evidence) if self.feedback else dict(evidence.diagnostics)
            tasks = details.get("per_task", {})
            if not isinstance(tasks, dict):
                raise ValueError("per_task feedback must be a mapping")
            for task, score in tasks.items():
                if (
                    not isinstance(task, str)
                    or isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                ):
                    raise ValueError("per_task feedback must contain finite scores")
                if task not in frontier or score > frontier[task]["score"]:
                    frontier[task] = {"candidate": name, "score": score}
            if best_score is None or evidence.score > best_score:
                best, best_score = name, evidence.score
            observations.append(
                {
                    "candidate": name,
                    "parent": parent,
                    "status": "evaluated",
                    "rationale": rationale,
                    "score": evidence.score,
                    "artifact_digest": evidence.artifact_digest,
                    "trial_id": evidence.candidate_id,
                    "feedback": details,
                }
            )

        evaluate("baseline", incumbent, None)
        for iteration in range(1, self.iterations + 1):
            request = ProposalRequest(
                iteration,
                self.objective,
                {name: self.adapter.files(candidate) for name, candidate in candidates.items()},
                tuple(copy.deepcopy(observations)),
                {"per_task": copy.deepcopy(frontier), "best": best},
            )

            # Persist a rejected attempt so resume does not repeat paid work.
            def propose(request=request):
                try:
                    return asdict(self.proposer.propose(request))
                except ProposalRejected as exc:
                    return {"proposal_failure": {"kind": exc.kind, "interaction": exc.interaction}}

            raw = (
                self.journal.call(
                    {"kind": "proposal", "input": asdict(request)},
                    propose,
                )
                if self.journal
                else propose()
            )
            name = f"iteration-{iteration:06d}"
            if set(raw) == {"proposal_failure"}:
                observations.append(
                    {
                        "candidate": name,
                        "parent": None,
                        "status": "proposal_failed",
                        "feedback": raw["proposal_failure"],
                    }
                )
                continue
            proposal = CodeProposal(**raw)
            try:
                if not isinstance(proposal.parent, str) or proposal.parent not in candidates:
                    raise CandidateValidationError("Proposer referenced an unknown parent")
                if not isinstance(proposal.rationale, str) or not proposal.rationale.strip():
                    raise CandidateValidationError("Proposer must explain its change")
                candidate = self.adapter.rebuild(candidates[proposal.parent], proposal.files)
            except CandidateValidationError as exc:
                observations.append(
                    {
                        "candidate": name,
                        "parent": proposal.parent,
                        "status": "rejected",
                        "rationale": proposal.rationale,
                        "rejection_reason": str(exc),
                    }
                )
                continue
            # An unscored submission outcome is feedback, not an eligible parent.
            # Infrastructure and evidence failures still propagate.
            try:
                evaluate(name, candidate, proposal.parent, proposal.rationale)
            except SearchNoSubmission as exc:
                observations.append(
                    {
                        "candidate": name,
                        "parent": proposal.parent,
                        "status": "no_submission",
                        "rationale": proposal.rationale,
                        "feedback": {"reason": str(exc)},
                    }
                )
                continue
            candidates[name] = candidate
        if self.journal:
            self.journal.finish()
        return WorkflowCandidateProposal(
            self.method_id,
            self.adapter.candidate_digest(incumbent),
            candidates[best],
            mutation_record={
                "selected": best,
                "parent": next(row["parent"] for row in observations if row["candidate"] == best),
            },
            search_record={
                "observations": observations,
                "frontier": frontier,
                "best": best,
                "iterations": self.iterations,
                "proposer": self.proposer.identity,
            },
        )
