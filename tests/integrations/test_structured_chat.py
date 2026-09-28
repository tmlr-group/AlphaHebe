"""Structured-chat source proposals keep the canonical controller boundary."""

import json
import shutil
from types import SimpleNamespace

import pytest

from alphahebe.integrations.structured_chat import StructuredChatCodeProposer
from alphahebe.methods.meta_harness.contracts import ProposalRequest


@pytest.fixture(autouse=True)
def syntax_runtime():
    if not all(shutil.which(name) for name in ("node", "bwrap")):
        pytest.skip("Structured proposal integration requires Node and Bubblewrap")


def request():
    return ProposalRequest(
        iteration=1,
        objective="Improve general task handling",
        population={"baseline": {"candidate.ts": "export default 1;"}},
        observations=(),
        frontier={},
    )


def proposer(tmp_path, payload, *, reason="stop"):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            id="response-1",
            choices=[
                SimpleNamespace(
                    finish_reason=reason,
                    message=SimpleNamespace(content=json.dumps(payload)),
                )
            ],
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return (
        StructuredChatCodeProposer(
            base_url="http://localhost:9000/v1", model="local", client=client, workspace=tmp_path
        ),
        calls,
    )


def test_structured_proposal_preserves_parent_and_file_set(tmp_path):
    model, calls = proposer(
        tmp_path,
        {
            "parent": "baseline",
            "files": {"candidate.ts": "export default 2;"},
            "rationale": "Tests one general change; evaluation pending.",
        },
    )
    result = model.propose(request())
    assert result.parent == "baseline"
    assert result.files == {"candidate.ts": "export default 2;"}
    assert result.interaction["transport"] == "structured_chat"
    assert result.interaction["response_id"] == "response-1"
    assert result.interaction["checks"][0]["returncode"] == 0
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert json.loads(calls[0]["messages"][1]["content"])["population"] == request().population
    assert "localhost" not in str(model.identity)


@pytest.mark.parametrize(
    "payload",
    [
        {"parent": "unknown", "files": {"candidate.ts": "x"}, "rationale": "r"},
        {"parent": "baseline", "files": {"other.ts": "x"}, "rationale": "r"},
        {"parent": "baseline", "files": {"candidate.ts": 1}, "rationale": "r"},
        {"parent": "baseline", "files": {"candidate.ts": "x"}, "rationale": ""},
        {"parent": "baseline", "files": {"candidate.ts": "x"}, "rationale": "r", "extra": 1},
    ],
)
def test_invalid_proposal_fails_closed(tmp_path, payload):
    model, _ = proposer(tmp_path, payload)
    with pytest.raises(ValueError):
        model.propose(request())


def test_truncated_proposal_fails_closed(tmp_path):
    model, _ = proposer(
        tmp_path,
        {"parent": "baseline", "files": {"candidate.ts": "x"}, "rationale": "r"},
        reason="length",
    )
    with pytest.raises(ValueError, match="did not complete"):
        model.propose(request())
