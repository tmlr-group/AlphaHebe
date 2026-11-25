"""Pinned API reference loading and pre-submission enforcement."""

import pytest

from alphahebe.integrations.api_references import api_reference, api_reference_gate
from alphahebe.integrations.pi.proposer import _instructions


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
    assert reference.sha256 not in prompt


def test_api_bearing_source_requires_complete_reference_read():
    reference = api_reference("pi")
    files = {"candidate.ts": "export default 2;"}
    reason = api_reference_gate(reference, files, set())
    assert "api:pi-1.5.0" in reason
    assert "read_history" in reason
    assert api_reference_gate(reference, files, {reference.document}) is None
    assert api_reference_gate(reference, {"solver.txt": "guidance"}, set()) is None


def test_opencode_reference_is_target_scoped():
    reference = api_reference("opencode")
    assert reference.document == "api:opencode-1.3.2"
    assert "experimental.chat.system.transform" in reference.content
    assert "tool.execute.after" in reference.content
    assert api_reference_gate(reference, {"plugin.js": "export default 1;"}, set())


def test_unknown_reference_is_rejected_instead_of_silently_disabled():
    from alphahebe.integrations.api_references import optional_api_reference

    with pytest.raises(ValueError, match="No packaged API reference"):
        optional_api_reference("unknown")
