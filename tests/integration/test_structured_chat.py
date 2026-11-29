"""Structured-chat source proposals keep the canonical controller boundary."""

import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


@pytest.fixture(autouse=True)
def syntax_runtime():
    pytest.importorskip("openai")
    if not shutil.which("node"):
        pytest.skip("Structured proposal parse checks require Node")


def request():
    return ProposalRequest(
        iteration=1,
        objective="Improve general task handling",
        population={"baseline": {"candidate.ts": "export default 1;"}},
        observations=(),
        frontier={},
    )


def proposer(tmp_path, payload, *, reason="stop", **options):
    from openai.types.chat import ChatCompletion

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return ChatCompletion(
            id="response-1",
            created=0,
            model="local",
            object="chat.completion",
            choices=[
                dict(
                    index=0,
                    finish_reason=reason,
                    message=dict(role="assistant", content=json.dumps(payload)),
                )
            ],
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return (
        StructuredChatCodeProposer(
            base_url="http://localhost:9000/v1",
            model="local",
            client=client,
            workspace=tmp_path,
            **options,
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


@pytest.mark.parametrize("text", ["", "Check arithmetic. 中文", "x" * 65536])
def test_text_slot_preserves_bytes_without_running_javascript(tmp_path, monkeypatch, text):
    model, _ = proposer(
        tmp_path,
        {"parent": "baseline", "files": {"solver.txt": text}, "rationale": "Prompt change"},
    )
    monkeypatch.setattr(
        "alphahebe.integrations.providers.structured_chat.subprocess.run",
        lambda *args, **kwargs: pytest.fail("Plain prompt was sent to the JS parser"),
    )
    result = model.propose(replace(request(), population={"baseline": {"solver.txt": "seed"}}))
    assert result.files == {"solver.txt": text}
    assert result.interaction["checks"][0]["scope"] == "prompt-text"
    assert (tmp_path / "iteration-000001/source/solver.txt").read_text() == text


@pytest.mark.parametrize("text", ["bad\0text", "中" * 21846, "\ud800"])
def test_invalid_text_is_unscored_and_next_round_can_repair_it(tmp_path, text):
    from alphahebe.integrations.bindings.source import (
        SourceMutationPolicy,
        SourceSelector,
        SourceTree,
        SourceWorkspaceMaterializer,
    )
    from alphahebe.integrations.bindings.source_search import PromptSourceMutation
    from alphahebe.optimization.lifecycle.contracts import TrialBudget
    from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer
    from tests.unit.text_opt_methods.test_meta_harness import Trials

    payload = {"parent": "baseline", "files": {"solver.txt": text}, "rationale": "Test change"}
    model, calls = proposer(tmp_path, payload)
    create = model._client.chat.completions.create

    def repair(**kwargs):
        request = json.loads(kwargs["messages"][1]["content"])
        if request["iteration"] == 2:
            assert request["observations"][-1]["status"] == "proposal_failed"
            assert set(request["population"]) == {"baseline"}
            payload["files"]["solver.txt"] = "Check the final answer."
        return create(**kwargs)

    model._client.chat.completions.create = repair
    materializer = SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector("solver.txt", "replace_file")}))
    )
    adapter = PromptSourceMutation(materializer)
    trials = Trials(adapter)
    result = MetaHarnessOptimizer(
        artifact_adapter=adapter,
        proposer=model,
        objective="Improve text",
        iterations=2,
    ).optimize(
        SourceTree("a" * 40, {"solver.txt": b"seed"}), budget=TrialBudget(3), run_trial=trials
    )
    assert len(calls) == 2 and trials.trials_used == 2
    assert result.search_record["observations"][1]["feedback"]["kind"] == "invalid_schema"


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


@pytest.mark.parametrize("thinking", [False, True])
def test_thinking_policy_is_explicit_and_part_of_replay_identity(tmp_path, thinking):
    payload = {
        "parent": "baseline",
        "files": {"candidate.ts": "export default 2;"},
        "rationale": "r",
    }
    model, calls = proposer(tmp_path, payload, enable_thinking=thinking)
    model.propose(request())
    assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": thinking}}
    assert "tools" not in calls[0]
    assert model.identity["enable_thinking"] is thinking
    default, default_calls = proposer(tmp_path / "default", payload)
    default.propose(request())
    assert "extra_body" not in default_calls[0]
    assert model.identity != default.identity


@pytest.mark.parametrize("thinking", ["false", 0, {}, []])
def test_invalid_thinking_policy_is_rejected(tmp_path, thinking):
    with pytest.raises(ValueError, match="enable_thinking"):
        proposer(tmp_path, {}, enable_thinking=thinking)


def test_truncated_reasoning_is_saved_without_a_candidate(tmp_path):
    from openai.types.chat import ChatCompletion

    response = ChatCompletion.model_validate(
        {
            "id": "qwen-truncated",
            "created": 0,
            "model": "qwen",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": "unfinished analysis",
                    },
                }
            ],
            "usage": {"prompt_tokens": 273, "completion_tokens": 1024, "total_tokens": 1297},
        }
    )
    model, _ = proposer(tmp_path, {})
    model._client.chat.completions.create = lambda **kwargs: response
    with pytest.raises(ValueError, match="did not complete"):
        model.propose(request())
    session = tmp_path / "iteration-000001"
    saved = json.loads((session / "attempts.json").read_text())
    assert saved[0]["choices"][0]["message"]["reasoning"] == "unfinished analysis"
    assert saved[0]["choices"][0]["finish_reason"] == "length"
    assert saved[0]["usage"]["completion_tokens"] == 1024
    assert not (session / "proposal.json").exists()
    assert json.loads((session / "status.json").read_text())["status"] == "failed"
