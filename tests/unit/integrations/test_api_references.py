"""Pinned API reference loading and pre-submission enforcement."""

from types import SimpleNamespace

import pytest

from alphahebe.integrations.pi.proposer import (
    PiCodeProposer,
    _instructions,
    _reference_retry_prompt,
)
from alphahebe.integrations.providers.api_references import api_reference, api_reference_gate
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


def test_pi_reference_is_packaged_complete_and_prompt_summarized():
    reference = api_reference("pi")
    assert reference.document == "api:pi-1.5.0"
    assert reference.version == "1.5.0"
    assert len(reference.content) < 16000
    assert "before_agent_start" in reference.content
    assert "tool_result" in reference.content
    assert "turn_end" in reference.content
    assert "sendUserMessage" in reference.content
    assert "pi.setSystemPrompt" in reference.content
    assert len(reference.sha256) == 64

    prompt = _instructions(reference)
    assert "read_history(document='api:pi-1.5.0')" in prompt
    assert "alphahebe/integrations/api_docs/pi-1.5.0.md" in prompt
    assert reference.summary in prompt
    assert "Before generating or changing API-bearing" in prompt
    assert "reference_required" in prompt
    assert "not a candidate rejection" in prompt
    assert reference.sha256 not in prompt


def test_api_bearing_source_requires_complete_reference_read():
    reference = api_reference("pi")
    files = {"candidate.ts": "export default 2;"}
    reason = api_reference_gate(reference, files, set())
    assert "api:pi-1.5.0" in reason
    assert "read_history" in reason
    assert api_reference_gate(reference, files, {reference.document}) is None
    assert api_reference_gate(reference, {"solver.txt": "guidance"}, set()) is None


def test_reference_retry_prompt_is_injected_with_bounded_budget():
    reference = api_reference("pi")
    prompt = _reference_retry_prompt(
        reference,
        remaining_calls=3,
        notes=["Existing public draft remains available."],
    )
    assert "Submission was paused" in prompt
    assert "not a candidate rejection" in prompt
    assert reference.content in prompt
    assert f'sha256="{reference.sha256}"' in prompt
    assert "Remaining total provider calls: 3" in prompt
    assert "Existing public draft remains available" in prompt


def test_unread_reference_retries_with_injected_document_not_hard_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "alphahebe.integrations.pi.proposer.check_proposal_source",
        lambda files, attempt, node, deadline: [
            {"file": filename, "returncode": 0} for filename in files
        ],
    )
    reference = api_reference("pi")
    request = ProposalRequest(
        1,
        "One general mechanism",
        {"baseline": {"candidate.ts": "export default 1;"}},
        (),
        {"best": "baseline"},
    )

    class Session:
        config = SimpleNamespace(max_model_calls=20, timeout_seconds=None)

        def __init__(self):
            self.invocations = []

        def run_durable(
            self,
            prompt,
            *,
            system_prompt,
            skills,
            tools,
            checkpoint,
            on_checkpoint,
            on_event,
            follow_up,
            model_call_limit,
            deadline,
        ):
            self.invocations.append(
                {
                    "checkpoint": checkpoint,
                    "follow_up": follow_up,
                    "system_prompt": system_prompt,
                }
            )
            handlers = {tool.name: tool.handler for tool in tools}
            if len(self.invocations) == 1:
                handlers["read_history"]({"document": "source:baseline:candidate.ts"})
                submitted = handlers["submit_proposal"](
                    {
                        "parent": "baseline",
                        "files": {"candidate.ts": "export default 2;"},
                        "rationale": "Existing public mechanism",
                    }
                )
                assert submitted["status"] == "reference_required"
                assert submitted["retryable"] is True
            else:
                assert "api-reference document='api:pi-1.5.0'" in follow_up
                submitted = handlers["submit_proposal"](
                    {
                        "parent": "baseline",
                        "files": {"candidate.ts": "export default 2;"},
                        "rationale": "Existing public mechanism",
                    }
                )
                assert submitted["accepted"] is True
            on_checkpoint(
                {
                    "schema": "alphahebe.pi-session.v1",
                    "messages": [],
                    "tool_receipts": [],
                    "provider_dispatches": len(self.invocations),
                    "phase": "running",
                }
            )
            return OptimizerSessionResult("done", {}, (), {})

    proposer = object.__new__(PiCodeProposer)
    proposer.workspace = tmp_path
    proposer.session = Session()
    proposer.delivery_retries = 1
    proposer.require_parent_observations = False
    proposer.api_reference = reference
    proposer.instructions = _instructions(reference)
    proposer.node = "node"

    proposal = proposer.propose(request)
    assert proposal.files == {"candidate.ts": "export default 2;"}
    assert len(proposer.session.invocations) == 2
    assert proposer.session.invocations[1]["checkpoint"] is not None
    assert "not a candidate rejection" in proposer.session.invocations[1]["follow_up"]
    assert proposal.interaction["reference_reminders"] == 1
    assert proposal.interaction["delivery_retries_used"] == 1
    assert (tmp_path / "iteration-000001/delivery.json").is_file()


def test_opencode_reference_is_target_scoped():
    reference = api_reference("opencode")
    assert reference.document == "api:opencode-1.3.2"
    assert "experimental.chat.system.transform" in reference.content
    assert "tool.execute.after" in reference.content
    assert api_reference_gate(reference, {"plugin.js": "export default 1;"}, set())


def test_unknown_reference_is_rejected_instead_of_silently_disabled():
    from alphahebe.integrations.providers.api_references import optional_api_reference

    with pytest.raises(ValueError, match="No packaged API reference"):
        optional_api_reference("unknown")
