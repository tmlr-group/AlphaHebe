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
from alphahebe.methods.meta_harness.contracts import CodeProposal, ProposalRequest
from alphahebe.runs.search_journal import SearchJournal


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

        def evaluate(name, candidate, parent):
            nonlocal best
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
            if not observations or evidence.score > max(row["score"] for row in observations):
                best = name
            observations.append(
                {
                    "candidate": name,
                    "parent": parent,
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
            raw = (
                self.journal.call(
                    {"kind": "proposal", "input": asdict(request)},
                    lambda request=request: asdict(self.proposer.propose(request)),
                )
                if self.journal
                else asdict(self.proposer.propose(request))
            )
            proposal = CodeProposal(**raw)
            if proposal.parent not in candidates:
                raise ValueError("Proposer referenced an unknown parent")
            if not isinstance(proposal.rationale, str) or not proposal.rationale.strip():
                raise ValueError("Proposer must explain its change")
            candidate = self.adapter.rebuild(candidates[proposal.parent], proposal.files)
            name = f"iteration-{iteration:06d}"
            candidates[name] = candidate
            evaluate(name, candidate, proposal.parent)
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
