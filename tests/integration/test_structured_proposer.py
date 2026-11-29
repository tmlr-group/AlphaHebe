"""JSON proposals use no model tools; submitted bytes are parsed without evaluation."""

import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphahebe.integrations.providers import structured_chat as module
from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRequest


@pytest.fixture
def request_data():
    return ProposalRequest(
        1,
        "Improve the allowed hook",
        {"baseline": {"candidate.ts": "export default function(pi) {}"}},
        (),
        {},
    )


def payload(request_data):
    return {
        "parent": "baseline",
        "files": request_data.population["baseline"],
        "rationale": "Test one hook",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"parent": "missing"},
        {"files": {"../outside.ts": "x"}},
        {"files": {}},
        {"rationale": ""},
        {"extra": True},
        {"files": {"candidate.ts": 1}},
    ],
)
def test_invalid_proposal_is_rejected(request_data, change):
    with pytest.raises(ValueError):
        module.parse_proposal(json.dumps({**payload(request_data), **change}), request_data)


def test_duplicate_json_keys_and_markdown_are_rejected(request_data):
    for text in ['{"parent":"a","parent":"b"}', "```json\n{}\n```"]:
        with pytest.raises(ValueError):
            module.parse_proposal(text, request_data)


@pytest.fixture
def model(monkeypatch):
    class Model:
        answers = []
        calls = []
        run_identity = {"model": "fixture"}

        def __init__(self, **kwargs):
            self.closed = False
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def close(self):
            self.closed = True

        def create(self, **kwargs):
            messages, timeout_s = kwargs["messages"], kwargs["timeout"]
            assert not self.closed
            assert timeout_s > 0
            self.calls.append(json.loads(json.dumps(messages)))
            from openai.types.chat import ChatCompletion

            return ChatCompletion(
                id="fixture",
                created=0,
                model="local",
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message=dict(role="assistant", content=self.answers.pop(0)),
                    )
                ],
            )

    original = module.StructuredChatCodeProposer.__init__

    def inject(self, **kwargs):
        original(self, **kwargs, client=Model())

    monkeypatch.setattr(module.StructuredChatCodeProposer, "__init__", inject)
    return Model


def proposer(tmp_path):
    if not shutil.which("node"):
        pytest.skip("Node unavailable")
    return module.StructuredChatCodeProposer(
        workspace=tmp_path,
        model="fixture",
        base_url="http://localhost/v1",
        api_key_env="TEST_KEY",
        timeout_seconds=10,
    )


def test_format_repair_checks_exact_bytes_and_supports_next_iteration(
    tmp_path, request_data, model
):
    selected = proposer(tmp_path)
    model.answers = [
        "bad JSON",
        json.dumps(payload(request_data)),
        json.dumps(payload(request_data)),
    ]
    result = selected.propose(request_data)
    assert result.interaction["attempts"] == 2
    assert result.files == request_data.population["baseline"]
    assert (tmp_path / "iteration-000001/source/candidate.ts").read_text() == result.files[
        "candidate.ts"
    ]
    assert result.interaction["checks"][0]["returncode"] == 0
    assert "without markdown" in model.calls[1][-1]["content"]
    selected.propose(replace(request_data, iteration=2))
    assert len(model.calls) == 3


def test_invalid_syntax_never_returns_a_candidate(tmp_path, request_data, model):
    selected = proposer(tmp_path)
    model.answers = [
        json.dumps({**payload(request_data), "files": {"candidate.ts": "export default {{{"}})
    ]
    with pytest.raises(ValueError, match="syntax check failed"):
        selected.propose(request_data)
    state = json.loads((tmp_path / "iteration-000001/status.json").read_text())
    assert state["status"] == "failed"
    assert not (tmp_path / "iteration-000001/proposal.json").exists()


def test_source_is_only_parsed_without_bubblewrap(tmp_path, request_data, model, monkeypatch):
    original_which = shutil.which

    def without_bubblewrap(name):
        return None if name == "bwrap" else original_which(name)

    monkeypatch.setattr(module.shutil, "which", without_bubblewrap)
    selected = proposer(tmp_path)
    marker = tmp_path / "must-not-exist"
    code = (
        "import './missing-dependency.mjs';\n"
        "import { writeFileSync } from 'node:fs';\n"
        f"writeFileSync({json.dumps(str(marker))}, 'executed');\n"
        "export default function(pi) {}\n"
    )
    model.answers = [json.dumps({**payload(request_data), "files": {"candidate.ts": code}})]
    result = selected.propose(request_data)
    assert result.files["candidate.ts"] == code
    assert result.interaction["checks"][0]["returncode"] == 0
    assert not marker.exists()
    assert selected.identity["isolation"] == "none-parse-only-v1"


def test_format_repair_is_bounded_and_does_not_fall_back(tmp_path, request_data, model):
    selected = proposer(tmp_path)
    model.answers = ["bad", "still bad"]
    with pytest.raises(ValueError):
        selected.propose(request_data)
    assert len(model.calls) == 2
    assert json.loads((tmp_path / "iteration-000001/status.json").read_text())["status"] == "failed"


def test_real_chat_transport_sends_no_tools_and_records_response(tmp_path, request_data):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            data = json.dumps(
                {
                    "id": "fixture",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "fixture",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(payload(request_data)),
                            },
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    if not shutil.which("node"):
        pytest.skip("Node unavailable")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            selected = module.StructuredChatCodeProposer(
                workspace=tmp_path,
                model="fixture",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                api_key_env="HEBE_TEST_KEY",
                timeout_seconds=10,
                enable_thinking=False,
                reasoning_effort="low",
            )
            result = selected.propose(request_data)
        finally:
            server.shutdown()
            thread.join()
    assert result.parent == "baseline"
    assert selected.identity["execution"] == "owned-http-process-v1"
    assert len(calls) == 1
    assert calls[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert calls[0]["reasoning_effort"] == "low"
    assert "extra_body" not in calls[0]
    assert "tools" not in calls[0] and "tool_choice" not in calls[0]
    assert json.loads(calls[0]["messages"][1]["content"])["population"] == request_data.population


@pytest.mark.parametrize("effort", [None, "low", "xhigh"])
def test_reasoning_effort_reaches_request_and_identity(tmp_path, request_data, effort):
    from openai.types.chat import ChatCompletion

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return ChatCompletion.model_validate(
            {
                "id": "effort-test",
                "created": 0,
                "model": "fixture",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(payload(request_data)),
                        },
                    }
                ],
            }
        )

    selected = module.StructuredChatCodeProposer(
        workspace=tmp_path,
        model="fixture",
        base_url="http://localhost/v1",
        reasoning_effort=effort,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )
    selected.propose(request_data)
    if effort is None:
        assert "reasoning_effort" not in calls[0]
        assert "reasoning_effort" not in selected.identity
    else:
        assert calls[0]["reasoning_effort"] == effort
        assert selected.identity["reasoning_effort"] == effort
