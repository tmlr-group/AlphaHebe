"""Provider-neutral bridge from one prompt slot to bounded Workflow search."""

from __future__ import annotations

from collections.abc import Callable

from alphahebe.artifacts import PromptPatch, RolePromptTarget, text_digest
from alphahebe.artifacts.errors import CandidateValidationError


class PromptFileAdapter:
    """Expose one authorized prompt as the agent optimizer's sole mutable file."""

    def __init__(
        self,
        digest_text: Callable[[str], str] = text_digest,
        validate_text: Callable[[str], None] | None = None,
        *,
        filename: str = "prompt.txt",
    ):
        if not isinstance(filename, str) or not filename or "/" in filename:
            raise ValueError("Prompt filename must be a simple nonempty name")
        self.digest_text = digest_text
        self.validate_text = validate_text
        self.filename = filename

    def files(self, candidate: str) -> dict[str, str]:
        return {self.filename: candidate}

    def candidate_digest(self, candidate: str) -> str:
        return self.digest_text(candidate)

    def rebuild(self, parent: str, files: dict[str, str]) -> str:
        if not isinstance(files, dict) or set(files) != {self.filename}:
            raise CandidateValidationError("Proposal must contain exactly the authorized prompt")
        candidate = files[self.filename]
        if not isinstance(candidate, str) or not candidate.strip():
            raise CandidateValidationError("Prompt candidate must be nonempty text")
        if self.validate_text is not None:
            try:
                self.validate_text(candidate)
            except ValueError as exc:
                raise CandidateValidationError(str(exc)) from exc
        if self.candidate_digest(candidate) == self.candidate_digest(parent):
            raise CandidateValidationError("Proposal did not change its parent")
        return candidate


class PromptWorkflowAdapter:
    """Reuse a provider's existing prompt storage and materialization contract.

    ``digest_text`` must reproduce the provider artifact version's digest, not
    merely hash raw text when the provider identity also includes a schema.
    ``validate_text`` binds provider-required placeholders/output fields before
    any evaluation. The provider retains final materialization authority.
    """

    def __init__(
        self,
        prompt_adapter,
        target: RolePromptTarget,
        *,
        digest_text: Callable[[str], str],
        validate_text: Callable[[str], None],
        method_id: str,
    ):
        if not isinstance(target, RolePromptTarget):
            raise TypeError("target must be a RolePromptTarget")
        if not isinstance(method_id, str) or not method_id:
            raise ValueError("method_id must be nonempty")
        self.prompt_adapter = prompt_adapter
        self.target = target
        self.digest_text = digest_text
        self.validate_text = validate_text
        self.method_id = method_id

    def read_config(self, version):
        return self.prompt_adapter.read_prompt(version, self.target)

    def candidate_digest(self, candidate: str):
        return self.digest_text(candidate)

    def validate_candidate(self, incumbent: str, candidate: str, mutation_policy):
        if mutation_policy != self.target:
            raise ValueError("Prompt mutation target differs from the authorized role")
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError("Prompt candidate must be nonempty text")
        self.validate_text(candidate)

    def materialize_workflow(self, parent, candidate: str, candidate_id: str):
        current = self.read_config(parent)
        self.validate_text(candidate)
        version = self.prompt_adapter.materialize(
            parent,
            PromptPatch(self.target, text_digest(current), candidate, self.method_id),
            candidate_id,
        )
        if version.artifact_digest != self.candidate_digest(candidate):
            raise ValueError("Provider prompt artifact digest changed after materialization")
        return version
