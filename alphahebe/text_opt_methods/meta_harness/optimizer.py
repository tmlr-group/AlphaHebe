"""Training-population search adapted from Stanford's basic Meta-Harness loop.

    upstream: stanford-iris-lab/meta-harness@44b9942127847f7421db70d8c7e48407f09a3c70

No proposer-memory treatment, forced subagents, or baseline-only parent policy.
The controller retains evaluation, mutation and promotion authority.
"""

from __future__ import annotations

from dataclasses import asdict

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.evidence.search import SearchNoSubmission
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.text_opt_methods.meta_harness.archive import SourceArchive
from alphahebe.text_opt_methods.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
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
        candidate_check=None,
        allow_unscored_seed=False,
    ):
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be nonempty")
        self.adapter, self.proposer = artifact_adapter, proposer
        self.objective, self.iterations = objective, iterations
        self.journal, self.feedback = journal, feedback
        self.candidate_check = candidate_check
        self.allow_unscored_seed = allow_unscored_seed

    def optimize(self, incumbent, *, budget, run_trial):
        if budget.max_trials - run_trial.trials_used < self.iterations + 1:
            raise ValueError("Meta-Harness budget must cover baseline plus every iteration")
        archive = SourceArchive(self.adapter)
        observations = archive.observations

        def evaluate(name, candidate, parent, rationale=None):
            evidence = run_trial.run(candidate, candidate_id=name, parent_id=parent)
            if evidence.artifact_digest != self.adapter.candidate_digest(candidate):
                raise ValueError("Training feedback artifact identity mismatch")
            details = self.feedback(evidence) if self.feedback else dict(evidence.diagnostics)
            archive.observe(name, candidate, parent, evidence, details, rationale)

        try:
            evaluate("baseline", incumbent, None)
        except SearchNoSubmission as exc:
            if not self.allow_unscored_seed:
                raise
            archive.candidates["baseline"] = incumbent
            observations.append(
                {
                    "candidate": "baseline",
                    "parent": None,
                    "status": "no_submission",
                    "feedback": {"reason": str(exc)},
                }
            )
        for iteration in range(1, self.iterations + 1):
            request = archive.request(iteration, self.objective)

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
                candidate = archive.rebuild(proposal)
                if self.candidate_check is not None:
                    self._check_candidate_effect(archive.candidates[proposal.parent], candidate)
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
        if self.journal:
            self.journal.finish()
        return WorkflowCandidateProposal(
            self.method_id,
            self.adapter.candidate_digest(incumbent),
            archive.candidates[archive.best or "baseline"],
            mutation_record={
                "selected": archive.best,
                "parent": next(
                    row["parent"]
                    for row in observations
                    if row["candidate"] == (archive.best or "baseline")
                ),
            },
            search_record={
                "recipe": "meta-harness-native-steps.v1",
                "observations": observations,
                "frontier": archive.frontier,
                "best": archive.best,
                "iterations": self.iterations,
                "proposer": self.proposer.identity,
            },
        )

    def _check_candidate_effect(self, parent, candidate):
        def check():
            return {"reason": self.candidate_check(parent, candidate)}

        receipt = (
            self.journal.call(
                {
                    "kind": "candidate_effect",
                    "parent": self.adapter.candidate_digest(parent),
                    "candidate": self.adapter.candidate_digest(candidate),
                },
                check,
            )
            if self.journal
            else check()
        )
        if receipt["reason"] is not None:
            raise CandidateValidationError(receipt["reason"])
