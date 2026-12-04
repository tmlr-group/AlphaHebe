"""Provider-neutral file-artifact and code-proposal contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

CandidateT = TypeVar("CandidateT")


class ProposalRejected(RuntimeError):
    """A completed model attempt was unusable, not an infrastructure failure."""

    def __init__(self, kind: str, interaction: dict | None = None):
        if kind not in {
            "invalid_json",
            "invalid_schema",
            "syntax",
            "truncated",
            "no_submission",
            "call_limit",
            "token_limit",
            "context_limit",
            "proposer_failed",
        }:
            raise ValueError("Unknown proposal rejection kind")
        super().__init__(kind)
        self.kind = kind
        self.interaction = interaction or {}


class FileArtifactAdapter(Protocol[CandidateT]):
    def files(self, candidate: CandidateT) -> dict[str, str]: ...

    def rebuild(self, parent: CandidateT, files: dict[str, str]) -> CandidateT:
        """Raise CandidateValidationError only for a recoverable invalid mutation."""
        ...

    def candidate_digest(self, candidate: CandidateT) -> str: ...


@dataclass(frozen=True)
class ProposalRequest:
    iteration: int
    objective: str
    population: dict[str, dict[str, str]]
    observations: tuple[dict[str, Any], ...]
    frontier: dict[str, Any]


@dataclass(frozen=True)
class CodeProposal:
    parent: str
    files: dict[str, str]
    rationale: str
    interaction: dict[str, Any]


class CodeProposer(Protocol):
    @property
    def identity(self) -> dict: ...

    def propose(self, request: ProposalRequest) -> CodeProposal: ...
