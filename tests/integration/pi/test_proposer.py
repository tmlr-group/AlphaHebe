"""Real pinned Pi SDK, controlled provider, no real model or benchmark calls."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphahebe.integrations.pi.proposer import PiCodeProposer
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    ProposalRejected,
    ProposalRequest,
)
from tests.integration.pi.test_session import real_pi as real_pi


@pytest.fixture
def provider():
    calls, control = [], {"steps": [], "position": 0, "force_compaction": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                tokens = control.setdefault("tokenize_calls", [])
                tokens.append(body)
                if len(tokens) in control.get("tokenize_disconnect", []):
                    self.close_connection = True
                    return
                if pause := control.get("tokenize_delay", {}).get(len(tokens)):
                    time.sleep(pause)
                status = control.get("tokenize_status", {}).get(len(tokens), 200)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if pause := control.get("tokenize_body_delay", {}).get(len(tokens)):
                    self.wfile.flush()
                    time.sleep(pause)
                self.wfile.write(
                    json.dumps(
                        {
                            "count": control.get("token_counts", {}).get(
                                len(tokens), control.get("token_count", 1024)
                            ),
                            "max_model_len": control.get("token_capacity", 262144),
                        }
                    ).encode()
                )
                return
            calls.append(body)
            if control.get("delay"):
                time.sleep(control["delay"])
            status = control.get("status_by_call", {}).get(len(calls), control.get("status"))
            if status:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "error": {
                                "message": control.get("error_message", "fixture provider error")
                            }
                        }
                    ).encode()
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            override = control.get("response_by_call", {}).get(len(calls))
            if override is not None:
                delta, reason = override
            elif not body.get("tools"):
                delta = {
                    "content": "## Goal\nPropose a general change.\n## Progress\n"
                    "Public documents remain available through read_history.\n"
                    "## Constraints\nNo private evidence."
                }
                reason = "stop"
            elif control["position"] < len(control["steps"]):
                name, arguments = control["steps"][control["position"]]
                control["position"] += 1
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call-{control['position']}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ]
                }
                reason = "tool_calls"
            else:
                delta = {"content": "Done."}
                reason = control.get("finish_reason", "stop")
            # Large reported usage deliberately triggers the real SDK's native
            # compactor in a bounded synthetic test; it is not model evidence.
            usage = {
                "prompt_tokens": control.get("forced_usage", 60000)
                if control["force_compaction"] and body.get("tools")
                else 100,
                "completion_tokens": 10,
                "total_tokens": 110,
            }
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            chunk = {
                "id": "fixture",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "fixture",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            end = {
                **chunk,
                "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                "usage": usage,
            }
            for item in (chunk, end):
                self.wfile.write(("data: " + json.dumps(item) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls, control
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def runtime(real_pi, url, **extra):
    node, sdk = real_pi
    return dict(
        provider="fixture",
        model="fixture",
        node=node,
        sdk_path=sdk,
        base_url=url,
        api_key_env="HEBE_TEST_KEY",
        max_tokens=81920,
        context_window=131072,
        thinking_level="medium",
        thinking_token_budget=8192,
        timeout_seconds=30,
        request_timeout_seconds=None,
        auto_compaction=True,
        compaction_reserve_tokens=86016,
        compaction_keep_recent_tokens=256,
        max_model_calls=20,
        verify_context_tokens=True,
        **extra,
    )


def request():
    return ProposalRequest(
        1,
        "One general mechanism",
        {"baseline": {"candidate.ts": "/*" + "public text " * 1800 + "*/\nexport default 1;"}},
        (
            {
                "candidate": "baseline",
                "status": "evaluated",
                "score": 1,
                "feedback": {"error": "public failure"},
            },
        ),
        {"best": "baseline"},
    )


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_real_pi_reads_pages_submits_and_persists_compaction(
    tmp_path, real_pi, provider, monkeypatch, compact, dynamic
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["force_compaction"] = compact
    control["steps"] = [
        ("read_history", {"document": "index"}),
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 0}),
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 16000}),
        (
            "submit_proposal",
            {
                "parent": "baseline",
                "files": {"candidate.ts": "export default 2;"},
                "rationale": "One public mechanism",
            },
        ),
    ]
    settings = runtime(real_pi, url)
    if dynamic:
        settings.pop("max_tokens")
        settings.pop("thinking_token_budget")
        settings.update(
            context_window=262144,
            thinking_level="xhigh",
            thinking_format="chat-template",
            thinking_level_map={"xhigh": "xhigh"},
            output_budget="remaining_context",
            temperature=0,
            top_p=1,
            generation_seed=7,
            compaction_reserve_tokens=32144,
            max_transient_retries=3,
        )
        control["forced_usage"] = 240000
    model = PiCodeProposer(workspace=tmp_path, runtime=settings)
    result = model.propose(request())
    assert result.files == {"candidate.ts": "export default 2;"}
    root = tmp_path / "iteration-000001"
    snapshot = json.loads((root / "checkpoint.json").read_text())
    assert snapshot["phase"] == "completed"
    assert [row["name"] for row in snapshot["tool_receipts"]] == ["read_history"] * 3 + [
        "submit_proposal"
    ]
    assert len(snapshot["tool_receipts"]) == 4
    assert all(
        set(x["function"]["name"] for x in call.get("tools", []))
        <= {"read_history", "submit_proposal"}
        for call in calls
    )
    assert "public text " not in calls[0]["messages"][-1]["content"]
    assert all(call.get("thinking_token_budget") == (None if dynamic else 8192) for call in calls)
    assert all(call.get("chat_template_kwargs", {}).get("enable_thinking") for call in calls)
    assert calls[0].get("max_tokens", calls[0].get("max_completion_tokens")) == (
        262144 - 1024 if dynamic else 81920
    )
    if dynamic:
        assert all(
            call["seed"] == 7 and call["top_p"] == 1 and call["temperature"] == 0 for call in calls
        )
    assert "synthetic-secret" not in json.dumps(snapshot)
    if compact:
        assert any(entry["type"] == "compaction" for entry in snapshot["pi_entries"])
        assert any(not call.get("tools") for call in calls)
        assert result.interaction["usage"]["compaction_model_calls"] >= 1
    assert result.interaction["usage"]["provider_dispatches"] == len(calls) <= 20
    assert result.interaction["delivery_retries_used"] == 0


def test_missing_submission_is_typed_rejection(tmp_path, real_pi, provider, monkeypatch):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, _, _ = provider
    with pytest.raises(ProposalRejected, match="no_submission"):
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())


def test_auth_failure_is_not_a_rejected_candidate(tmp_path, real_pi, provider, monkeypatch):
    from alphahebe.integrations.pi.session import PiSessionError

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["status"] = 401
    with pytest.raises(PiSessionError) as caught:
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert not isinstance(caught.value, ProposalRejected)
    assert len(calls) == 1


def test_history_cannot_read_host_paths_and_source_must_be_complete(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, _, control = provider
    control["steps"] = [
        ("read_history", {"document": "/etc/passwd"}),
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 16000}),
        (
            "submit_proposal",
            {
                "parent": "baseline",
                "files": {"candidate.ts": "export default 2;"},
                "rationale": "Incomplete read",
            },
        ),
    ]
    with pytest.raises(ProposalRejected, match="no_submission"):
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    snapshot = json.loads((tmp_path / "iteration-000001/checkpoint.json").read_text())
    assert "Unknown document" in snapshot["tool_receipts"][0]["result"]["error"]
    assert snapshot["tool_receipts"][-1]["result"]["accepted"] is False


def test_api_source_submission_requires_complete_reference_read(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission(), valid_submission()]
    control["response_by_call"] = {
        4: ({"content": "Submission paused pending API reference."}, "stop")
    }
    model = PiCodeProposer(
        workspace=tmp_path,
        runtime=runtime(real_pi, url),
        api_reference="pi",
    )
    result = model.propose(request())
    assert result.files == {"candidate.ts": "export default 2;"}
    assert "api:pi-1.5.0" in json.dumps(calls[0]["messages"])
    assert len(calls) == 5
    assert "Submission was paused" in json.dumps(calls[4]["messages"])
    assert "# Pi 1.5.0 extension contract" in json.dumps(calls[4]["messages"])
    assert result.interaction["delivery_retries_used"] == 1
    assert result.interaction["reference_reminders"] == 1
    snapshot = json.loads((tmp_path / "iteration-000001/checkpoint.json").read_text())
    receipts = snapshot["tool_receipts"]
    assert receipts[2]["name"] == "submit_proposal"
    assert receipts[2]["result"]["accepted"] is False
    assert receipts[2]["result"]["status"] == "reference_required"
    assert receipts[2]["result"]["retryable"] is True
    assert "complete API reference" in receipts[2]["result"]["error"]
    assert [row["name"] for row in receipts] == [
        "read_history",
        "read_history",
        "submit_proposal",
        "submit_proposal",
    ]
    assert model.identity["api_reference"]["document"] == "api:pi-1.5.0"
    ledger = json.loads((tmp_path / "iteration-000001/delivery.json").read_text())
    assert [row["reference_reminders"] for row in ledger["attempts"]] == [1, 0]


def test_model_call_budget_is_recoverable(tmp_path, real_pi, provider, monkeypatch):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = [("read_history", {"document": "index"})] * 5
    settings = runtime(real_pi, url)
    settings["max_model_calls"] = 2
    with pytest.raises(ProposalRejected, match="call_limit"):
        PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert len(calls) == 2


def test_syntax_feedback_can_be_fixed_in_same_pi_session(tmp_path, real_pi, provider, monkeypatch):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, _, control = provider
    control["steps"] = [
        ("read_history", {"document": "source:baseline:candidate.ts"}),
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 16000}),
        (
            "submit_proposal",
            {
                "parent": "baseline",
                "files": {"candidate.ts": "export default ("},
                "rationale": "Bad syntax",
            },
        ),
        (
            "submit_proposal",
            {
                "parent": "baseline",
                "files": {"candidate.ts": "export default 2;"},
                "rationale": "Fixed same mechanism",
            },
        ),
    ]
    result = PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert result.files == {"candidate.ts": "export default 2;"}
    snapshot = json.loads((tmp_path / "iteration-000001/checkpoint.json").read_text())
    rejected = snapshot["tool_receipts"][2]["result"]
    assert rejected["accepted"] is False and rejected["error"] == "syntax"
    assert "SyntaxError" in rejected["diagnostics"]


def test_checked_submission_survives_budget_stop_on_closing_message(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = [
        ("read_history", {"document": "source:baseline:candidate.ts"}),
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 16000}),
        (
            "submit_proposal",
            {
                "parent": "baseline",
                "files": {"candidate.ts": "export default 2;"},
                "rationale": "Checked before cap",
            },
        ),
    ]
    settings = runtime(real_pi, url)
    settings["max_model_calls"] = 3
    result = PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert result.files == {"candidate.ts": "export default 2;"}
    assert result.interaction["terminal_rejection"] == "call_limit"
    assert len(calls) == result.interaction["usage"]["provider_dispatches"] == 3


def test_context_overflow_never_sends_generation_request(tmp_path, real_pi, provider, monkeypatch):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["token_count"] = 50000
    with pytest.raises(ProposalRejected, match="context_limit"):
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert calls == []


def test_no_request_timeout_allows_delayed_response(tmp_path, real_pi, provider, monkeypatch):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["delay"] = 0.2
    with pytest.raises(ProposalRejected, match="no_submission"):
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert len(calls) == 2


def source_steps():
    return [
        ("read_history", {"document": "source:baseline:candidate.ts"}),
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 16000}),
    ]


def valid_submission():
    return (
        "submit_proposal",
        {
            "parent": "baseline",
            "files": {"candidate.ts": "export default 2;"},
            "rationale": "Finish the existing public mechanism",
        },
    )


def test_thinking_only_stop_supplements_saved_context_once(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    control["response_by_call"] = {
        3: ({"reasoning_content": "Public working notes: export default 2."}, "stop")
    }
    result = PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert result.files == {"candidate.ts": "export default 2;"}
    assert len(calls) == 4
    assert "Public working notes" in json.dumps(calls[3]["messages"])
    assert result.interaction["delivery_retries_used"] == 1
    root = tmp_path / "iteration-000001"
    assert (root / "delivery-attempt-00/checkpoint.json").is_file()
    snapshot = json.loads((root / "checkpoint.json").read_text())
    assert snapshot["provider_dispatches"] == len(calls)
    assert [x["name"] for x in snapshot["tool_receipts"]] == [
        "read_history",
        "read_history",
        "submit_proposal",
    ]


@pytest.mark.parametrize(
    "retries,success,expected_calls", [(0, False, 3), (1, False, 4), (2, True, 5)]
)
def test_delivery_retries_are_configurable_and_bounded(
    tmp_path, real_pi, provider, monkeypatch, retries, success, expected_calls
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    control["response_by_call"] = {
        n: ({"reasoning_content": "Existing public draft."}, "stop") for n in (3, 4)
    }
    proposer = PiCodeProposer(
        workspace=tmp_path, runtime=runtime(real_pi, url), delivery_retries=retries
    )
    if success:
        assert proposer.propose(request()).files == {"candidate.ts": "export default 2;"}
    else:
        with pytest.raises(ProposalRejected, match="no_submission"):
            proposer.propose(request())
    assert len(calls) == expected_calls


def test_twenty_call_cap_covers_initial_work_and_supplement(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = (
        source_steps() + [("read_history", {"document": "index"})] * 17 + [valid_submission()]
    )
    result = PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert len(calls) == 20
    assert result.interaction["usage"]["provider_dispatches"] == 20
    assert result.interaction["delivery_retries_used"] == 1
    ledger = json.loads((tmp_path / "iteration-000001/delivery.json").read_text())
    assert [x["dispatch_limit"] for x in ledger["attempts"]] == [19, 20]


def test_checked_receipt_survives_transient_closing_failure_without_resubmission(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    control["status_by_call"] = {4: 503}
    result = PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert len(calls) == 4
    assert result.interaction["delivery_retries_used"] == 0
    assert result.interaction["terminal_rejection"] == "PiSessionInterrupted"
    assert result.files == {"candidate.ts": "export default 2;"}


def test_interruption_continues_public_context_without_repeating_reads(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    control["status_by_call"] = {3: 503}
    result = PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert len(calls) == 4
    assert result.interaction["delivery_retries_used"] == 1
    snapshot = json.loads((tmp_path / "iteration-000001/checkpoint.json").read_text())
    assert [x["name"] for x in snapshot["tool_receipts"]] == [
        "read_history",
        "read_history",
        "submit_proposal",
    ]


def test_loose_invalid_source_is_never_adopted_as_delivery(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    bad = valid_submission()
    bad[1]["files"]["candidate.ts"] = "export default ("
    control["steps"] = source_steps() + [bad]
    with pytest.raises(ProposalRejected, match="no_submission"):
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    root = tmp_path / "iteration-000001"
    assert (root / "submission-0000/source/candidate.ts").exists()
    assert not (root / "proposal.json").exists()
    assert len(calls) == 5


@pytest.mark.parametrize("value", [True, -1, 1.5, "1", 20])
def test_bad_delivery_configuration_fails_before_runtime(tmp_path, real_pi, provider, value):
    url, calls, _ = provider
    with pytest.raises(ValueError, match="delivery_retries"):
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url), delivery_retries=value)
    assert calls == []


def test_proposer_cannot_configure_more_than_twenty_calls(tmp_path, real_pi, provider):
    url, calls, _ = provider
    settings = runtime(real_pi, url)
    settings["max_model_calls"] = 21
    with pytest.raises(ValueError, match="max_model_calls"):
        PiCodeProposer(workspace=tmp_path, runtime=settings)
    assert calls == []


def test_repeated_service_interruption_remains_fatal(tmp_path, real_pi, provider, monkeypatch):
    from alphahebe.integrations.pi.session import PiSessionInterrupted

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["status"] = 503
    with pytest.raises(PiSessionInterrupted):
        PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url)).propose(request())
    assert len(calls) == 2
    assert json.loads((tmp_path / "iteration-000001/status.json").read_text())["status"] == "fatal"
    assert not (tmp_path / "iteration-000001/proposal.json").exists()


def test_original_deadline_does_not_start_a_new_delivery_budget(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["delay"] = 0.5
    settings = runtime(real_pi, url)
    settings["timeout_seconds"] = 0.1
    with pytest.raises(TimeoutError):
        PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert len(calls) <= 1
    assert not (tmp_path / "iteration-000001/delivery-attempt-01").exists()


def test_mutated_saved_receipt_is_not_a_fallback_candidate(
    tmp_path, real_pi, provider, monkeypatch
):
    from alphahebe.integrations.pi.session import PiSessionError

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    proposer = PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url))
    invoke = proposer.session.run_durable

    def corrupt(*args, **kwargs):
        result = invoke(*args, **kwargs)
        path = tmp_path / "iteration-000001/proposal.json"
        value = json.loads(path.read_text())
        value["files"]["candidate.ts"] = "export default 99;"
        path.write_text(json.dumps(value))
        return result

    monkeypatch.setattr(proposer.session, "run_durable", corrupt)
    with pytest.raises(PiSessionError, match="differs from its checked receipt"):
        proposer.propose(request())
    assert len(calls) == 4


def test_failed_delivery_does_not_block_next_proposal_iteration(
    tmp_path, real_pi, provider, monkeypatch
):
    from dataclasses import replace

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    proposer = PiCodeProposer(workspace=tmp_path, runtime=runtime(real_pi, url))
    with pytest.raises(ProposalRejected, match="no_submission"):
        proposer.propose(request())
    assert len(calls) == 2
    control["steps"] = source_steps() + [valid_submission()]
    result = proposer.propose(replace(request(), iteration=2))
    assert result.files == {"candidate.ts": "export default 2;"}
    assert result.interaction["usage"]["provider_dispatches"] == 4
    assert len(calls) == 6


def test_native_transient_retry_dispatches_share_the_same_budget(
    tmp_path, real_pi, provider, monkeypatch
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    control["status_by_call"] = {1: 503}
    settings = runtime(real_pi, url)
    settings["max_transient_retries"] = 1
    result = PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert len(calls) == 5
    assert result.interaction["usage"]["provider_dispatches"] == 5
    assert result.interaction["delivery_retries_used"] == 0
    snapshot = json.loads((tmp_path / "iteration-000001/checkpoint.json").read_text())
    assert snapshot["provider_dispatches"] == 5


@pytest.mark.parametrize("count", [None, True, -1, 0, 21])
def test_checkpoint_cannot_drop_or_reset_bounded_dispatch_count(count):
    from alphahebe.integrations.pi.checkpoint import session_checkpoint

    binding = {"identity": {"max_model_calls": 20}, "tools": []}
    state = session_checkpoint(None, binding)
    state["messages"] = [
        {"role": "assistant", "content": [{"type": "text", "text": "Done"}], "stopReason": "stop"}
    ]
    if count is None:
        state.pop("provider_dispatches")
    else:
        state["provider_dispatches"] = count
    with pytest.raises(ValueError, match="dispatch|budget"):
        session_checkpoint(state, binding)


def test_service_failure_at_reserved_call_is_not_hidden_as_missing_submission(
    tmp_path, real_pi, provider, monkeypatch
):
    from alphahebe.integrations.pi.session import PiSessionInterrupted

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["status_by_call"] = {2: 503}
    settings = runtime(real_pi, url)
    settings["max_model_calls"] = 2
    settings["max_transient_retries"] = 1
    with pytest.raises(PiSessionInterrupted):
        PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert len(calls) == 2
    status = json.loads((tmp_path / "iteration-000001/status.json").read_text())
    assert status["status"] == "fatal"


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_tokenizer_transient_retries_preserve_generation_and_tool_budget(
    tmp_path, real_pi, provider, monkeypatch, status
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    control["tokenize_status"] = {1: status}
    settings = runtime(real_pi, url)
    settings["max_transient_retries"] = 3
    result = PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert result.files == {"candidate.ts": "export default 2;"}
    assert len(control["tokenize_calls"]) == 5
    assert len(calls) == result.interaction["usage"]["provider_dispatches"] == 4
    assert control["tokenize_calls"][0] == control["tokenize_calls"][1]


@pytest.mark.parametrize("status,attempts", [(401, 1), (400, 1), (503, 4)])
def test_tokenizer_retry_limit_and_permanent_errors(
    tmp_path, real_pi, provider, monkeypatch, status, attempts
):
    from alphahebe.integrations.pi.session import PiSessionError

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["tokenize_status"] = dict.fromkeys(range(1, 10), status)
    settings = runtime(real_pi, url)
    settings["max_transient_retries"] = 3
    with pytest.raises(PiSessionError):
        PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert len(control["tokenize_calls"]) == attempts
    assert calls == []


@pytest.mark.parametrize("persistent", [False, True])
def test_remaining_context_overflow_compacts_once_and_preserves_tools(
    tmp_path, real_pi, provider, monkeypatch, persistent
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    control["token_counts"] = {3: 131072}
    if persistent:
        control["token_counts"][5] = 131072
    settings = runtime(real_pi, url)
    settings.pop("max_tokens")
    settings.pop("thinking_token_budget")
    settings["output_budget"] = "remaining_context"
    if persistent:
        with pytest.raises(ProposalRejected, match="context_limit"):
            PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    else:
        result = PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
        assert result.files == {"candidate.ts": "export default 2;"}
        assert result.interaction["usage"]["provider_dispatches"] == 5
    summaries = [body for body in calls if not body.get("tools")]
    assert len(summaries) == 1
    snapshot = json.loads((tmp_path / "iteration-000001/checkpoint.json").read_text())
    assert [item["name"] for item in snapshot["tool_receipts"]].count("read_history") == 2
    assert len(control["tokenize_calls"]) == (5 if persistent else 6)


@pytest.mark.parametrize("overflow", ["counted", "provider"])
def test_restored_tool_result_recovers_overflow_without_repeating_tool(
    tmp_path, real_pi, provider, monkeypatch, overflow
):
    from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession, PiSessionError
    from alphahebe.optimization.lifecycle.contracts.session import OptimizerTool

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = [("read_evidence", {})]
    settings = runtime(real_pi, url)
    settings.pop("max_tokens")
    settings.pop("thinking_token_budget")
    settings["output_budget"] = "remaining_context"
    session = PiOptimizerSession(PiOptimizerConfig(**settings))
    executions, snapshots, events = [], [], []
    tool = OptimizerTool(
        "read_evidence",
        "Read public evidence",
        {"type": "object"},
        lambda args: executions.append(args) or {"evidence": "public evidence " * 1800},
    )

    def interrupt(snapshot):
        snapshots.append(json.loads(json.dumps(snapshot)))
        if any(message["role"] == "toolResult" for message in snapshot["messages"]):
            raise RuntimeError("Fixture checkpoint interruption")

    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run_durable(
            "Inspect evidence",
            system_prompt="Use public evidence",
            skills=[],
            tools=[tool],
            on_checkpoint=interrupt,
        )
    if overflow == "counted":
        control["token_counts"] = {len(control["tokenize_calls"]) + 1: 131072}
    else:
        control["status_by_call"] = {len(calls) + 1: 400}
        control["error_message"] = "maximum context length exceeded"
    result = session.run_durable(
        "Inspect evidence",
        system_prompt="Use public evidence",
        skills=[],
        tools=[tool],
        checkpoint=snapshots[-1],
        on_checkpoint=snapshots.append,
        on_event=events.append,
    )
    assert result.text == "Done."
    assert executions == [{}]
    assert sum(event["type"] == "context_recovery" for event in events) == 1
    assert sum(not body.get("tools") for body in calls) == 1
    assert snapshots[-1]["phase"] == "completed"


@pytest.mark.parametrize("failure", ["disconnect", "timeout", "body_timeout"])
def test_tokenizer_network_recovery_keeps_original_generation_payload(
    tmp_path, real_pi, provider, monkeypatch, failure
):
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control["steps"] = source_steps() + [valid_submission()]
    settings = runtime(real_pi, url)
    settings["max_transient_retries"] = 1
    if failure == "disconnect":
        control["tokenize_disconnect"] = [1]
    else:
        control["tokenize_body_delay" if failure == "body_timeout" else "tokenize_delay"] = {1: 0.5}
        settings["request_timeout_seconds"] = 0.2
    result = PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert result.files == {"candidate.ts": "export default 2;"}
    assert len(calls) == 4
    assert len(control["tokenize_calls"]) == 5


@pytest.mark.parametrize("count,capacity", [(True, 262144), (-1, 262144), (1024, 65536)])
def test_invalid_tokenizer_metadata_fails_without_retry_or_compaction(
    tmp_path, real_pi, provider, monkeypatch, count, capacity
):
    from alphahebe.integrations.pi import PiSessionError

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    control.update(token_count=count, token_capacity=capacity)
    settings = runtime(real_pi, url)
    settings.pop("max_tokens")
    settings.pop("thinking_token_budget")
    settings.update(output_budget="remaining_context", max_transient_retries=3)
    with pytest.raises(PiSessionError):
        PiCodeProposer(workspace=tmp_path, runtime=settings).propose(request())
    assert calls == []
    assert len(control["tokenize_calls"]) == 1


def test_selected_parent_observation_requires_all_pages(tmp_path, real_pi, provider, monkeypatch):
    from dataclasses import replace

    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    url, calls, control = provider
    original = request()
    observation = dict(original.observations[0])
    observation["feedback"] = {
        "rounds": [
            {
                "problem": "p " * 1500,
                "source": "s " * 1500,
                "verdict": {"score": i},
                "marker": f"SOLVE_{i}_END",
            }
            for i in range(1, 4)
        ]
    }
    original = replace(original, observations=(observation,))
    submission = {
        "parent": "baseline",
        "files": {"candidate.ts": "export default 2;"},
        "rationale": "One public mechanism",
    }
    control["steps"] = [
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 0}),
        ("read_history", {"document": "source:baseline:candidate.ts", "offset": 16000}),
        ("submit_proposal", submission),
        ("read_history", {"document": "observation:0", "offset": 0}),
        ("submit_proposal", submission),
        ("read_history", {"document": "observation:0", "offset": 16000}),
        ("submit_proposal", submission),
    ]
    model = PiCodeProposer(
        workspace=tmp_path, runtime=runtime(real_pi, url), require_parent_observations=True
    )
    result = model.propose(original)
    assert result.files == submission["files"]
    messages = json.dumps(calls[-1]["messages"])
    assert messages.count("parent_observations_required") == 2
    assert all(f"SOLVE_{i}_END" in messages for i in range(1, 4))
    assert model.identity["parent_observations"] == "complete-before-delivery-v1"
