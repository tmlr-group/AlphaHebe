"""Constructed native-token transport tests, not live optimization evidence."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphahebe.integrations.providers.bounded_chat import (
    ChatOptimizerConfig,
    ChatOptimizerSession,
    ChatSessionError,
)
from alphahebe.optimization.lifecycle.contracts.session import (
    OptimizerSessionInterrupted,
    OptimizerTool,
)


def response(calls=None):
    return {
        "model": "fixture",
        "prompt_token_ids": [1, 2],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        "choices": [
            {
                "token_ids": [1, 2],
                "logprobs": {"content": [{"logprob": -1}, {"logprob": -1}]},
                "finish_reason": "tool_calls" if calls else "stop",
                "message": {"content": None if calls else "done", "tool_calls": calls},
            }
        ],
    }


def call(arguments='{"x":2}'):
    return {
        "id": "call-1",
        "type": "function",
        "function": {"name": "measure", "arguments": arguments},
    }


@pytest.fixture
def make_session(tmp_path, monkeypatch):
    pytest.importorskip("jsonschema", reason="Optional bounded-chat validator is not installed")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    config = ChatOptimizerConfig(
        model="fixture",
        base_url="http://127.0.0.1:1/v1",
        tokenizer_path=tmp_path,
        context_window=128,
        max_tokens=32,
        min_output_tokens=8,
    )

    def create(responses=(), **changes):
        resume = changes.pop("resume", False)
        session = ChatOptimizerSession(
            replace(config, **changes),
            state_path=tmp_path / "budget.json",
            scope="fixture-run",
            resume=resume,
        )
        session._tokenizer = SimpleNamespace(
            eos_token_id=2, apply_chat_template=lambda *a, **k: [1, 2]
        )
        monkeypatch.setattr(session, "preflight", lambda: session.identity)
        pending = list(responses)

        def request(body, timeout, credential):
            value = pending.pop(0)
            if isinstance(value, Exception):
                raise value
            return copy.deepcopy(value)

        monkeypatch.setattr(session, "_request", request)
        return session

    return create


def tool(effects):
    return OptimizerTool(
        "measure",
        "Measure controlled value",
        {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        },
        lambda arguments: effects.append(arguments) or {"score": 10},
        strict_arguments=True,
    )


def run(session, tools=(), checkpoint=None, save=lambda state: None, prompt="objective"):
    return session.run_durable(
        prompt,
        system_prompt="system",
        skills=(),
        tools=tools,
        checkpoint=checkpoint,
        on_checkpoint=save,
    )


def test_restart_result_before_ack_does_not_repeat_effect(make_session):
    effects = []
    saved = []

    def save(state):
        saved.append(copy.deepcopy(state))
        if state["receipts"] and "result" in state["receipts"][0]:
            raise RuntimeError("constructed exit before ACK")

    first = make_session([response([call()])])
    with pytest.raises(RuntimeError, match="before ACK"):
        run(first, [tool(effects)], save=save)
    assert effects == [{"x": 2}]
    budget = json.loads(first.path.read_text())
    assert budget["requests"] == budget["tools"] == 1
    second = make_session([response()], resume=True)
    final = []
    assert (
        run(
            second,
            [tool(effects)],
            checkpoint=saved[-1],
            save=lambda x: final.append(copy.deepcopy(x)),
        ).text
        == "done"
    )
    assert effects == [{"x": 2}]
    assert json.loads(second.path.read_text())["requests"] == 2
    third = make_session([], resume=True)
    assert run(third, [tool(effects)], checkpoint=final[-1]).text == "done"


def test_request_budget_survives_new_segment_and_new_instance(make_session):
    assert run(make_session([response()], max_requests=2)).text == "done"
    assert (
        run(make_session([response()], max_requests=2, resume=True), prompt="next segment").text
        == "done"
    )
    with pytest.raises(ChatSessionError, match="budget exhausted"):
        run(make_session([], max_requests=2, resume=True), prompt="third segment")


def test_transient_request_consumes_budget_before_retry(make_session):
    first = make_session([OptimizerSessionInterrupted("constructed lost response")], max_requests=1)
    saved = []
    with pytest.raises(OptimizerSessionInterrupted):
        run(first, save=lambda s: saved.append(s))
    assert json.loads(first.path.read_text())["requests"] == 1
    with pytest.raises(ChatSessionError, match="budget exhausted"):
        run(make_session([], max_requests=1, resume=True), checkpoint=saved[-1])


def test_controller_deadline_tightens_request_and_survives_next_session(make_session, monkeypatch):
    import time

    session = make_session()
    timeouts = []

    def request(body, timeout, credential):
        timeouts.append(timeout)
        return response()

    monkeypatch.setattr(session, "_request", request)
    session.run_durable(
        "objective",
        system_prompt="system",
        skills=(),
        tools=(),
        checkpoint=None,
        on_checkpoint=lambda _: None,
        deadline=time.monotonic() + 0.5,
    )
    expiry = json.loads(session.path.read_text())["deadline"]
    assert 0 < timeouts[0] <= 0.5
    later = make_session([response()], resume=True)
    later.run_durable(
        "next objective",
        system_prompt="system",
        skills=(),
        tools=(),
        checkpoint=None,
        on_checkpoint=lambda _: None,
        deadline=time.monotonic() + 300,
    )
    assert json.loads(later.path.read_text())["deadline"] == expiry


def test_expired_controller_deadline_never_requests_but_allows_completed_replay(make_session):
    import time

    session = make_session([response()])
    saved = []
    run(session, save=lambda state: saved.append(copy.deepcopy(state)))
    reopened = make_session([], resume=True)
    result = reopened.run_durable(
        "objective",
        system_prompt="system",
        skills=(),
        tools=(),
        checkpoint=saved[-1],
        on_checkpoint=lambda _: None,
        deadline=time.monotonic() - 1,
    )
    assert result.text == "done"
    with pytest.raises(TimeoutError, match="before dispatch"):
        reopened.run_durable(
            "another objective",
            system_prompt="system",
            skills=(),
            tools=(),
            checkpoint=None,
            on_checkpoint=lambda _: None,
            deadline=time.monotonic() - 1,
        )


def test_missing_budget_refuses_resume_and_same_instance_reset(make_session):
    first = make_session([response()])
    run(first)
    first.path.unlink()
    with pytest.raises(ChatSessionError, match="Missing runtime budget"):
        run(first)
    with pytest.raises(ChatSessionError, match="Missing runtime budget"):
        run(make_session([], resume=True))


def test_changed_scope_identity_rejects_before_request(make_session):
    first = make_session([response()])
    run(first)
    second = make_session([])
    second.scope = "different-run"
    with pytest.raises(ChatSessionError, match="budget identity"):
        run(second)


@pytest.mark.parametrize("arguments", ['{"x":"2"}', '{"x":true}', '{"x":2,"extra":1}'])
def test_strict_raw_arguments_never_dispatch(make_session, arguments):
    effects = []
    saved = []
    session = make_session([response([call(arguments)]), response()])
    assert (
        run(session, [tool(effects)], save=lambda s: saved.append(copy.deepcopy(s))).text == "done"
    )
    assert effects == []
    receipt = saved[-1]["receipts"][0]
    assert receipt["result"] == receipt["rejection"]
    assert receipt["result"]["status"] == "rejected" and receipt["acknowledged"]
    assert saved[-1]["messages"][-1]["role"] == "tool"
    assert json.loads(session.path.read_text())["tools"] == 1
    assert json.loads(session.path.read_text())["requests"] == 2


@pytest.mark.parametrize("arguments", ['{"x":', "[]", "true", "null"])
def test_malformed_or_nonobject_raw_arguments_remain_fatal(make_session, arguments):
    effects = []
    with pytest.raises(ChatSessionError):
        run(make_session([response([call(arguments)])]), [tool(effects)])
    assert not effects


def test_schema_invalid_batch_has_zero_effects_then_corrected_batch_can_execute(make_session):
    effects, saved = [], []
    invalid = response([call('{"x":"bad"}'), {**call(), "id": "valid-but-aborted"}])
    corrected = response([{**call('{"x":4}'), "id": "corrected"}])
    session = make_session([invalid, corrected, response()])
    assert (
        run(session, [tool(effects)], save=lambda s: saved.append(copy.deepcopy(s))).text == "done"
    )
    assert effects == [{"x": 4}]
    receipts = saved[-1]["receipts"]
    assert all(r["result"] == r["rejection"] for r in receipts[:2])
    assert "Another call" in receipts[1]["result"]["error"]
    assert "rejection" not in receipts[2]
    assert json.loads(session.path.read_text())["tools"] == 3
    assert json.loads(session.path.read_text())["requests"] == 3


@pytest.mark.parametrize("after_result", [False, True])
def test_rejected_schema_receipt_recovers_without_dispatch_or_budget_reset(
    make_session, after_result
):
    effects, saved = [], []

    def interrupt(state):
        saved.append(copy.deepcopy(state))
        if state["receipts"] and ("result" in state["receipts"][0]) == after_result:
            raise RuntimeError("constructed rejection checkpoint crash")

    first = make_session([response([call('{"x":"bad"}')])])
    with pytest.raises(RuntimeError, match="rejection checkpoint crash"):
        run(first, [tool(effects)], save=interrupt)
    assert not effects
    assert json.loads(first.path.read_text())["requests"] == 1
    assert json.loads(first.path.read_text())["tools"] == 1
    second = make_session(
        [response([{**call('{"x":5}'), "id": "corrected"}]), response()], resume=True
    )
    assert run(second, [tool(effects)], checkpoint=saved[-1]).text == "done"
    assert effects == [{"x": 5}]
    assert json.loads(second.path.read_text())["requests"] == 3
    assert json.loads(second.path.read_text())["tools"] == 2


@pytest.mark.parametrize("tamper", ["remove_rejection", "change_rejection", "forge_result"])
def test_forged_schema_rejection_receipt_is_refused_before_dispatch(make_session, tamper):
    effects, saved = [], []
    first = make_session([response([call('{"x":"bad"}')]), response()])
    run(first, [tool(effects)], save=lambda s: saved.append(copy.deepcopy(s)))
    state = next(s for s in saved if s["receipts"] and "result" in s["receipts"][0])
    receipt = state["receipts"][0]
    if tamper == "remove_rejection":
        del receipt["rejection"]
    elif tamper == "change_rejection":
        receipt["rejection"]["error"] = "forged"
    else:
        receipt["result"] = {"score": 100}
    with pytest.raises(ChatSessionError, match="Malformed saved"):
        run(make_session([], resume=True), [tool(effects)], checkpoint=state)
    assert not effects


def test_schema_rejections_still_obey_tool_quota_before_any_dispatch(make_session):
    effects = []
    batch = response([call('{"x":"bad"}'), {**call(), "id": "valid"}])
    session = make_session([batch], max_tool_calls=1)
    with pytest.raises(ChatSessionError, match="Tool budget"):
        run(session, [tool(effects)])
    assert not effects and json.loads(session.path.read_text())["tools"] == 0


@pytest.mark.parametrize(
    "mutation", ["prompt", "eos", "length", "reasoning", "usage", "logprob", "token_type"]
)
def test_incomplete_or_mismatched_native_evidence_never_dispatch(make_session, mutation):
    value = response([call()])
    choice = value["choices"][0]
    if mutation == "prompt":
        value["prompt_token_ids"] = [9, 2]
    if mutation == "eos":
        choice["token_ids"] = [1, 1]
    if mutation == "length":
        choice["finish_reason"] = "length"
    if mutation == "reasoning":
        choice["message"]["reasoning"] = "unexpected thinking"
    if mutation == "usage":
        value["usage"]["prompt_tokens"] = 9
    if mutation == "logprob":
        choice["logprobs"]["content"][0]["logprob"] = True
    if mutation == "token_type":
        choice["token_ids"] = [True, 2]
    effects = []
    with pytest.raises(ChatSessionError):
        run(make_session([value]), [tool(effects)])
    assert not effects


def test_tool_quota_applies_before_batch_dispatch(make_session):
    value = response([call(), {**call(), "id": "call-2"}])
    effects = []
    with pytest.raises(ChatSessionError, match="Tool budget"):
        run(make_session([value], max_tool_calls=1), [tool(effects)])
    assert effects == []


def test_exact_context_and_request_size_refuse_before_network(make_session):
    first = make_session([], context_window=32, max_tokens=16, min_output_tokens=8)
    first._tokenizer.apply_chat_template = lambda *a, **k: [1] * 30
    with pytest.raises(ChatSessionError, match="Initial full prompt"):
        run(first)
    assert json.loads(first.path.read_text())["requests"] == 0


@pytest.mark.parametrize("changed_arguments", [{"x": 3}, {"x": True}, {"x": "2"}])
def test_checkpoint_changed_receipt_does_not_dispatch(make_session, changed_arguments):
    saved = []
    effects = []
    session = make_session([response([call()]), response()])
    run(session, [tool(effects)], save=lambda state: saved.append(copy.deepcopy(state)))
    state = next(s for s in saved if s["receipts"] and not s["receipts"][0].get("acknowledged"))
    state["receipts"][0]["arguments"] = changed_arguments
    with pytest.raises(ChatSessionError, match="Malformed saved"):
        run(make_session([], resume=True), [tool(effects)], checkpoint=state)
    assert effects == [{"x": 2}]


@pytest.mark.parametrize(
    "change",
    [
        {"base_url": "http://user:secret@localhost/v1"},
        {"base_url": "http://localhost/v1?secret=x"},
        {"context_window": True},
        {"max_requests": 0},
        {"max_tokens": 128},
        {"top_p": float("nan")},
        {"api_key_env": "literal-key!"},
        {"temperature": -1},
        {"generation_seed": True},
    ],
)
def test_config_rejects_invalid_or_credential_bearing_inputs(tmp_path, change):
    values = dict(
        model="fixture",
        base_url="http://localhost/v1",
        tokenizer_path=tmp_path,
        context_window=128,
        max_tokens=32,
        min_output_tokens=8,
    )
    with pytest.raises(ValueError):
        ChatOptimizerConfig(**{**values, **change})


def test_fixed_recipe_round_trips_explicit_chat_config_without_loading_engines(tmp_path):
    from alphahebe.workflows.fixed.config import parse_pipeline_config
    from alphahebe.workflows.numeric.objective import fixed_recipe

    config = ChatOptimizerConfig(
        model="fixture",
        base_url="http://127.0.0.1:1/v1",
        tokenizer_path=tmp_path / "tokenizer",
        context_window=8192,
    )
    recipe = fixed_recipe(config, output=tmp_path / "run", run_id="configured-chat")
    restored = parse_pipeline_config(recipe.identity["configuration"], base_dir=tmp_path)
    assert restored.optimizer_config == config
    assert restored.identity == recipe.identity
    assert restored.search["controller_session_rollover"]
    assert (
        restored.search["iterations"],
        restored.search["max_trials"],
        restored.search["max_tool_calls"],
        restored.search["revision"]["max_revisions"],
    ) == (1, 6, 64, 2)


def test_completed_checkpoint_read_does_not_require_live_credentials(make_session, monkeypatch):
    monkeypatch.setenv("CHAT_FIXTURE_KEY", "private-fixture-credential")
    first = make_session([response()], api_key_env="CHAT_FIXTURE_KEY")
    saved = []
    run(first, save=lambda s: saved.append(copy.deepcopy(s)))
    monkeypatch.delenv("CHAT_FIXTURE_KEY")
    assert (
        run(
            make_session([], api_key_env="CHAT_FIXTURE_KEY", resume=True), checkpoint=saved[-1]
        ).text
        == "done"
    )


def test_credential_echo_is_not_persisted(make_session, monkeypatch):
    secret = 'private-credential-with-quote"and-newline\n'
    monkeypatch.setenv("CHAT_FIXTURE_KEY", secret)
    value = response()
    value["choices"][0]["message"]["content"] = secret
    session = make_session([value], api_key_env="CHAT_FIXTURE_KEY")
    saved = []
    with pytest.raises(ChatSessionError, match="credential echoed"):
        run(session, save=lambda s: saved.append(copy.deepcopy(s)))
    assert secret not in json.dumps(saved)
    assert secret not in session.path.read_text()


@pytest.mark.parametrize("status", [200, 503])
def test_real_loopback_transport_uses_explicit_endpoint_without_ambient_proxy(
    make_session, monkeypatch, status
):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    observed = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            observed.append(
                (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )
            data = json.dumps(response()).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    session = make_session([], base_url=f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setattr(session, "_request", ChatOptimizerSession._request.__get__(session))
    try:
        if status == 200:
            assert run(session).text == "done"
        else:
            with pytest.raises(OptimizerSessionInterrupted, match="503"):
                run(session)
        assert observed[0][0] == "/v1/chat/completions"
        assert observed[0][1]["return_token_ids"] is True
        assert observed[0][1]["max_tokens"] == 32
        assert json.loads(session.path.read_text())["requests"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("checkpoint", [[], "invalid", 1])
def test_nonobject_checkpoint_refused_before_request(make_session, checkpoint):
    session = make_session()
    with pytest.raises(ChatSessionError, match="identity"):
        run(session, checkpoint=checkpoint)
    assert not session.path.exists()


@pytest.mark.parametrize("phase", ["headers", "body"])
def test_trickling_http_cannot_extend_total_deadline_or_refund_request(
    make_session, monkeypatch, phase
):
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    observed = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            observed.append(True)
            try:
                if phase == "headers":
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Trickle: ")
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", "100000")
                    self.end_headers()
                for _ in range(100):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.02)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    session = make_session(
        [],
        base_url=f"http://127.0.0.1:{server.server_port}/v1",
        timeout_seconds=0.4,
        request_timeout_seconds=5,
        max_requests=1,
    )
    monkeypatch.setattr(session, "_request", ChatOptimizerSession._request.__get__(session))
    try:
        started = time.monotonic()
        with pytest.raises(OptimizerSessionInterrupted, match="deadline"):
            run(session)
        assert time.monotonic() - started < 1.5
        assert len(observed) == 1
        assert json.loads(session.path.read_text())["requests"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_nonobject_budget_refused_before_request(make_session):
    session = make_session()
    session.path.write_text("[]")
    with pytest.raises(ChatSessionError, match="budget identity"):
        run(session)


def test_loaded_tokenizer_drift_refused_before_dispatch(make_session, monkeypatch):
    session = make_session()
    session._tokenizer_files = session.identity["tokenizer_files"]
    (session.config.tokenizer_path / "tokenizer.json").write_text('{"changed":true}')
    monkeypatch.setattr(session, "preflight", ChatOptimizerSession.preflight.__get__(session))
    with pytest.raises(ChatSessionError, match="changed after loading"):
        run(session)
    assert not session.path.exists()


def test_prompt_tokens_match_native_envelope_and_wire_parameter_order(make_session, monkeypatch):
    """Templates can serialize tool dictionaries in insertion order, as Qwen does."""
    import hashlib

    session = make_session()

    def render(messages, *, tools, **kwargs):
        raw = json.dumps({"messages": messages, "tools": tools}).encode()
        return [int.from_bytes(hashlib.sha256(raw).digest()[:4], "big"), 2]

    session._tokenizer.apply_chat_template = render

    def request(body, timeout, credential):
        # Native APIs reconstruct typed envelopes, retaining wire parameter order.
        native_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "parameters": t["function"]["parameters"],
                },
            }
            for t in body["tools"]
        ]
        result = response()
        result["prompt_token_ids"] = render(body["messages"], tools=native_tools)
        return result

    monkeypatch.setattr(session, "_request", request)
    assert run(session, [tool([])]).text == "done"
