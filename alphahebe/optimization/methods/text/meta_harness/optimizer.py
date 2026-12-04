"""Training-population search adapted from Stanford's basic Meta-Harness loop.

    upstream: stanford-iris-lab/meta-harness@44b9942127847f7421db70d8c7e48407f09a3c70

No proposer-memory treatment, forced subagents, or baseline-only parent policy.
The controller retains evaluation, mutation and promotion authority.
"""

from __future__ import annotations

from dataclasses import asdict
from itertools import count

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.optimization.evidence.search import SearchNoSubmission
from alphahebe.optimization.lifecycle.contracts.errors import OutputRetryExhausted
from alphahebe.optimization.methods.text.meta_harness.archive import SourceArchive
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
)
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
        candidate_check=None,
        allow_unscored_baseline: bool = False,
        reconcile_proposal=None,
        reconcile_candidate_effect=None,
        retry_rejected_proposals: bool = False,
        max_proposal_retries: int | None = None,
    ):
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be nonempty")
        self.adapter, self.proposer = artifact_adapter, proposer
        self.objective, self.iterations = objective, iterations
        self.journal, self.feedback = journal, feedback
        self.candidate_check = candidate_check
        self.allow_unscored_baseline = allow_unscored_baseline
        self.reconcile_proposal = reconcile_proposal
        self.reconcile_candidate_effect = reconcile_candidate_effect
        self.retry_rejected_proposals = retry_rejected_proposals
        self.max_proposal_retries = max_proposal_retries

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
            if not self.allow_unscored_baseline:
                raise
            archive.seed_unscored(incumbent, str(exc))
        dispatches = count(1)
        for iteration in range(1, self.iterations + 1):
            name = f"iteration-{iteration:06d}"
            for attempt in count(1):
                proposal, candidate, rejection = self._propose_candidate(
                    archive, next(dispatches), name
                )
                if rejection is None:
                    break
                if self.retry_rejected_proposals:
                    rejection["attempt"] = attempt
                observations.append(rejection)
                if not self.retry_rejected_proposals:
                    break
                if self.max_proposal_retries is not None and attempt > self.max_proposal_retries:
                    raise OutputRetryExhausted("proposer", attempt, logical_round=iteration)
            if rejection is not None:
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
            archive.candidates[archive.best] if archive.best is not None else incumbent,
            mutation_record={
                "selected": archive.best,
                "parent": next(
                    (row["parent"] for row in observations if row["candidate"] == archive.best),
                    None,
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

    def _propose_candidate(self, archive, dispatch, name):
        request = archive.request(dispatch, self.objective)

        def propose():
            try:
                return asdict(self.proposer.propose(request))
            except ProposalRejected as exc:
                return {"proposal_failure": {"kind": exc.kind, "interaction": exc.interaction}}

        raw = (
            self.journal.call(
                {"kind": "proposal", "input": asdict(request)},
                propose,
                reconcile=self.reconcile_proposal,
            )
            if self.journal
            else propose()
        )
        if set(raw) == {"proposal_failure"}:
            return (
                None,
                None,
                {
                    "candidate": name,
                    "parent": None,
                    "status": "proposal_failed",
                    "feedback": raw["proposal_failure"],
                },
            )
        proposal = CodeProposal(**raw)
        try:
            candidate = archive.rebuild(proposal)
            if self.candidate_check is not None:
                self._check_candidate_effect(archive.candidates[proposal.parent], candidate)
        except CandidateValidationError as exc:
            return (
                None,
                None,
                {
                    "candidate": name,
                    "parent": proposal.parent,
                    "status": "rejected",
                    "rationale": proposal.rationale,
                    "rejection_reason": str(exc),
                },
            )
        return proposal, candidate, None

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
                reconcile=(
                    lambda request: {
                        "request": request,
                        "result": {"reason": self.reconcile_candidate_effect(parent, candidate)},
                    }
                )
                if self.reconcile_candidate_effect is not None
                else None,
            )
            if self.journal
            else check()
        )
        if receipt["reason"] is not None:
            raise CandidateValidationError(receipt["reason"])
