"""Measured source archive and frontier steps for native source-search recipes."""

from __future__ import annotations

import copy
import math
from typing import Any

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal, ProposalRequest


class SourceArchive:
    """Only receipt-bound, measured sources can become proposal parents.

    Mutation remains with the artifact adapter and execution remains with the
    controller. This owner only projects authorized history, validates a proposed
    parent/edit and admits already measured candidates into the search frontier.
    """

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter
        self.candidates: dict[str, Any] = {}
        self.observations: list[dict[str, Any]] = []
        self.frontier: dict[str, dict[str, Any]] = {}
        self.best: str | None = None
        self.best_score: float | None = None
        self._receipt_ids: set[str] = set()

    def request(self, iteration: int, objective: str) -> ProposalRequest:
        if not self.candidates:
            raise ValueError("Source proposal requires a measured baseline")
        frontier = {"per_task": copy.deepcopy(self.frontier), "best": self.best}
        if scope := getattr(self.adapter, "edit_scope", None):
            frontier["edit_scope"] = scope
        return ProposalRequest(
            iteration,
            objective,
            {name: self.adapter.files(candidate) for name, candidate in self.candidates.items()},
            tuple(copy.deepcopy(self.observations)),
            frontier,
        )

    def seed_unscored(self, candidate: Any, reason: str) -> None:
        """Keep the initial source editable without inventing a score or winner."""
        if self.candidates or self.observations:
            raise ValueError("An unscored seed must be the first observation")
        self.candidates["baseline"] = candidate
        self.observations.append(
            {
                "candidate": "baseline",
                "parent": None,
                "status": "unscored",
                "artifact_digest": self.adapter.candidate_digest(candidate),
                "feedback": {"reason": reason},
            }
        )

    def rebuild(self, proposal: CodeProposal) -> Any:
        if not isinstance(proposal.parent, str) or proposal.parent not in self.candidates:
            raise CandidateValidationError("Proposer referenced an unknown parent")
        if not isinstance(proposal.rationale, str) or not proposal.rationale.strip():
            raise CandidateValidationError("Proposer must explain its change")
        return self.adapter.rebuild(self.candidates[proposal.parent], proposal.files)

    def observe(
        self,
        name: str,
        candidate: Any,
        parent: str | None,
        evidence: Any,
        details: dict[str, Any],
        rationale: str | None = None,
    ) -> None:
        """Validate every score and receipt before changing any archive state."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Source candidate name must be nonempty")
        if name in self.candidates:
            raise ValueError("Source candidate is already measured")
        if (
            not isinstance(evidence.candidate_id, str)
            or not evidence.candidate_id.strip()
            or evidence.candidate_id in self._receipt_ids
        ):
            raise ValueError("Source admission requires a unique nonempty execution receipt")
        if parent is not None and parent not in self.candidates:
            raise ValueError("Source receipt references an unmeasured parent")
        if evidence.artifact_digest != self.adapter.candidate_digest(candidate):
            raise ValueError("Training feedback artifact identity mismatch")
        if (
            isinstance(evidence.score, bool)
            or not isinstance(evidence.score, (int, float))
            or not math.isfinite(evidence.score)
        ):
            raise ValueError("Training feedback must contain a finite score")
        if not isinstance(details, dict):
            raise ValueError("Training feedback must be a mapping")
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
        for task, score in tasks.items():
            if task not in self.frontier or score > self.frontier[task]["score"]:
                self.frontier[task] = {"candidate": name, "score": score}
        if self.best_score is None or evidence.score > self.best_score:
            self.best, self.best_score = name, evidence.score
        self._receipt_ids.add(evidence.candidate_id)
        self.candidates[name] = candidate
        self.observations.append(
            {
                "candidate": name,
                "parent": parent,
                "status": "evaluated",
                "rationale": rationale,
                "score": evidence.score,
                "artifact_digest": evidence.artifact_digest,
                "trial_id": evidence.candidate_id,
                "feedback": copy.deepcopy(details),
            }
        )
