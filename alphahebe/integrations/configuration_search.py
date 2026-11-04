"""Expose a bounded configuration artifact to the agent's file-proposal tools."""

from __future__ import annotations

from alphahebe.artifacts.errors import CandidateValidationError


class ConfigurationFileAdapter:
    """A JSON proposal view, not a source-tree artifact or executable file.

    The existing configuration adapter owns serialization and mutation policy.
    The integration supplies semantic validation before a proposal uses a trial.
    """

    def __init__(self, adapter, validate):
        self.adapter, self.validate = adapter, validate

    def files(self, candidate):
        self.validate(candidate)
        return {"agent.json": self.adapter.serialize_artifact(candidate)}

    def proposal_instructions(self):
        """Expose only the trusted adapter's existing scope in the file-tool format."""
        return (
            'Return the complete configuration JSON in files["agent.json"]. '
            + self.adapter.mutation_instructions()
        )

    def candidate_digest(self, candidate):
        return self.adapter.candidate_digest(candidate)

    def rebuild(self, parent, files):
        # Invalid trusted state is fatal, not feedback about a new proposal.
        self.validate(parent)
        if not isinstance(files, dict) or set(files) != {"agent.json"}:
            raise CandidateValidationError("Proposal must contain exactly agent.json")
        if not isinstance(files["agent.json"], str):
            raise CandidateValidationError("agent.json must be JSON text")
        try:
            candidate, _ = self.adapter.parse_artifact(parent, files["agent.json"])
            self.validate(candidate)
        except (ValueError, TypeError, KeyError, PermissionError) as exc:
            raise CandidateValidationError(str(exc)) from exc
        return candidate
