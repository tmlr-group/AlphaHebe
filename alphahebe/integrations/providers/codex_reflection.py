"""Use the isolated Codex proposer as the existing optimizer MessageLLM port."""

from itertools import count
from pathlib import Path

from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


class CodexReflectionLLM:
    def __init__(self, *, workspace, kind="codex", **settings):
        from alphahebe.integrations.providers.codex import CodexProposer
        from alphahebe.integrations.providers.codex_remote import RemoteCodexProposer

        provider = {"codex": CodexProposer, "codex_remote": RemoteCodexProposer}[kind]
        self.proposer = provider(workspace=workspace, **settings)
        self.run_identity = self.proposer.identity
        existing = [
            int(path.name.removeprefix("iteration-"))
            for path in Path(workspace).glob("iteration-*")
            if path.name.removeprefix("iteration-").isdigit()
        ]
        self.calls = count(max(existing, default=0) + 1)

    def proposal_scope(self):
        """Method owners group all calls for one candidate in this context."""
        return self.proposer.proposal_scope()

    def propose(self, messages):
        return self.propose_with_timeout(messages, timeout_s=self.proposer.timeout)

    def propose_with_timeout(self, messages, *, timeout_s):
        return self.propose_observed_with_timeout(messages, timeout_s=timeout_s).text

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        number = next(self.calls)
        request = ProposalRequest(
            number,
            "Produce the optimizer response requested in the supplied messages. "
            "Write its complete text into candidate.txt. "
            "Preserve requested JSON or XML formatting. "
            "The messages describe the optimizer computation for this call.",
            {"baseline": {"candidate.txt": ""}},
            ({"messages": messages},),
            {},
        )
        proposal = self.proposer.propose_with_timeout(request, timeout_s=timeout_s)
        if proposal.parent != "baseline" or set(proposal.files) != {"candidate.txt"}:
            raise ValueError("Codex reflection must return exactly candidate.txt")
        text = proposal.files["candidate.txt"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Codex reflection returned no text")
        return MessageLLMResult(text, f"codex-{number}", proposal.interaction)

    def close(self):
        pass
