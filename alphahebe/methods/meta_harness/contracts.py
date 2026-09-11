"""Provider-neutral file-artifact and code-proposal contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

CandidateT = TypeVar("CandidateT")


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
