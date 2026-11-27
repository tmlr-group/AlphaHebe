"""Target harness boundaries with synthetic sessions and the actual pinned Pi SDK."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.integrations.pi.target import (
    HARNESS_SCHEMA,
    MAX_ANSWER_BYTES,
    MAX_HARNESS_BYTES,
    TargetPiError,
    TargetPiRunner,
    validate_target_harness,
)
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult


def harness(stages=None):
    return {
        "schema": HARNESS_SCHEMA,
        "system_prompt": "Solve problems using a measured, general procedure.",
        "stages": stages or ["Produce the complete answer."],
        "submit_description": "Submit the complete final answer without wrappers.",
    }


class ScriptedSession:
    identity = {"backend": "synthetic-target", "model": "fixed"}

    def __init__(self, *, submit=True, double=False, fail=False, identity_change=False):
        self.calls = []
        self.submit, self.double, self.fail = submit, double, fail
        self.identity_change = identity_change

    def run(self, prompt, *, system_prompt, skills, tools, on_event=None):
        assert skills == ()
        self.calls.append(
            {
                "input": json.loads(prompt),
                "system": system_prompt,
                "tools": [t.name for t in tools],
                "skills": skills,
            }
        )
        if self.fail:
            raise RuntimeError("Synthetic target failure")
        event = {"type": "fixture", "safe": True}
        if on_event:
            on_event(event)
        if tools and self.submit:
            tools[0].handler({"text": "genuine tool-submitted answer"})
            if self.double:
                tools[0].handler({"text": "second answer"})
        identity = {**self.identity, "skills": [], "tools": [t.name for t in tools]}
        if self.identity_change:
            identity["model"] = "substituted"
        return OptimizerSessionResult(
            "working notes, not the submitted answer",
            {"input": 10, "output": 5, "total": 15, "model_calls": 1, "reported_cost": None},
            (event,),
            identity,
        )


def test_stage_changes_affect_actual_inputs_calls_and_only_trusted_submission():
    one = ScriptedSession()
    simple = TargetPiRunner(one).run("Public synthetic problem", harness())
    two = ScriptedSession()
    changed = harness(["Make a plan first.", "Review the plan and answer."])
    changed["system_prompt"] = "Use explicit checking."
    observed = []
    staged = TargetPiRunner(two).run("Public synthetic problem", changed, on_event=observed.append)
    assert len(one.calls) == 1 and len(two.calls) == 2
    assert two.calls[0]["tools"] == []
    assert two.calls[1]["tools"] == ["submit_answer"]
    assert two.calls[0]["input"]["previous_stage_outputs"] == []
    assert two.calls[1]["input"]["previous_stage_outputs"] == [staged.stages[0]["output"]]
    assert two.calls[1]["input"]["stage_instructions"] == "Review the plan and answer."
    assert "Use explicit checking." in two.calls[0]["system"]
    assert all(c["skills"] == () for c in one.calls + two.calls)
    assert all(
        set(c["input"])
        == {"problem", "stage_index", "stage_count", "stage_instructions", "previous_stage_outputs"}
        for c in two.calls
    )
    assert staged.answer == "genuine tool-submitted answer"
    assert staged.answer != staged.stages[-1]["output"]
    assert staged.harness_sha256 != simple.harness_sha256
    assert staged.answer_sha256 == hashlib.sha256(staged.answer.encode()).hexdigest()
    assert staged.usage["model_calls"] == 2 and staged.usage["reported_cost"] is None
    assert [e["stage_index"] for e in observed if e["type"] == "target_stage_started"] == [0, 1]
    changed["stages"][0] = "later mutation"
    assert "later mutation" not in staged.stages[0]["rendered_input"]


@pytest.mark.parametrize("field", ["model", "auth", "source", "tools", "ground_truth", "history"])
def test_candidate_cannot_add_runtime_permissions_or_answer_fields(field):
    session = ScriptedSession()
    with pytest.raises(ValueError, match="exactly"):
        TargetPiRunner(session).run("Public problem", {**harness(), field: "forbidden"})
    assert session.calls == []


@pytest.mark.parametrize("stages", [[], ["x"] * 4, "not-a-list", [1], [""]])
def test_invalid_workflow_rejected_before_model(stages):
    value = harness()
    value["stages"] = stages
    with pytest.raises(ValueError):
        validate_target_harness(value)


def test_oversized_harness_and_problem_are_rejected_without_truncation():
    value = harness()
    value["system_prompt"] = "x" * MAX_HARNESS_BYTES
    session = ScriptedSession()
    with pytest.raises(ValueError, match="truncation"):
        TargetPiRunner(session).run("Public problem", value)
    with pytest.raises(ValueError, match="truncation"):
        TargetPiRunner(session).run("x" * (MAX_ANSWER_BYTES + 1), harness())
    assert session.calls == []


@pytest.mark.parametrize(
    "session,match",
    [
        (ScriptedSession(submit=False), "without calling"),
        (ScriptedSession(double=True), "more than one"),
        (ScriptedSession(identity_change=True), "identity differs"),
    ],
)
def test_no_submission_duplicates_and_model_substitution_are_not_success(session, match):
    with pytest.raises(TargetPiError, match=match):
        TargetPiRunner(session).run("Public problem", harness())


def test_failed_stage_is_not_retried_or_followed_by_another_stage():
    session = ScriptedSession(fail=True)
    with pytest.raises(RuntimeError, match="Synthetic target failure"):
        TargetPiRunner(session).run("Public problem", harness(["plan", "answer"]))
    assert len(session.calls) == 1


def test_partial_failure_preserves_completed_stage_and_next_actual_input(monkeypatch):
    session = ScriptedSession()
    original = session.run
    events = []

    def fail_second(prompt, **kwargs):
        assert events[-1]["type"] == "target_stage_started"
        if session.calls:
            raise RuntimeError("private-provider-detail-must-not-log")
        return original(prompt, **kwargs)

    monkeypatch.setattr(session, "run", fail_second)
    with pytest.raises(RuntimeError):
        TargetPiRunner(session).run(
            "Public task", harness(["Plan", "Answer"]), on_event=events.append
        )
    completed = [e for e in events if e["type"] == "target_stage_completed"]
    assert len(completed) == 1 and completed[0]["stage_index"] == 0
    started = [e for e in events if e["type"] == "target_stage_started"]
    assert json.loads(started[1]["rendered_input"])["previous_stage_outputs"] == [
        completed[0]["output"]
    ]
    assert completed[0]["usage"]["model_calls"] == 1
    assert events[-1] == {
        "type": "target_stage_failed",
        "stage_index": 1,
        "error_type": "RuntimeError",
    }
    assert "private-provider-detail" not in json.dumps(events)


@pytest.mark.parametrize("fail_at", ["target_stage_started", "target_stage_completed"])
def test_event_sink_failure_stops_before_additional_model_calls(fail_at):
    session = ScriptedSession()

    def sink(event):
        if event["type"] == fail_at:
            raise OSError("Synthetic failed durable log")

    with pytest.raises(OSError, match="durable log"):
        TargetPiRunner(session).run("Public task", harness(["Plan", "Answer"]), on_event=sink)
    assert len(session.calls) == (0 if fail_at == "target_stage_started" else 1)


@pytest.mark.parametrize(
    "arguments,error",
    [
        ({"text": "x" * (MAX_ANSWER_BYTES + 1)}, ValueError),
        ({"text": ""}, ValueError),
        ({"source": "not the authorized field"}, TargetPiError),
    ],
)
def test_submission_is_bounded_and_has_no_alternate_answer_fields(arguments, error, monkeypatch):
    session = ScriptedSession(submit=False)
    original = session.run

    def submit(prompt, **kwargs):
        kwargs["tools"][0].handler(arguments)
        return original(prompt, **kwargs)

    monkeypatch.setattr(session, "run", submit)
    with pytest.raises(error):
        TargetPiRunner(session).run("Public problem", harness())


def test_prior_notes_exceeding_next_input_budget_are_not_silently_truncated(monkeypatch):
    session = ScriptedSession()
    original = session.run

    def large_output(prompt, **kwargs):
        return replace(original(prompt, **kwargs), text="n" * MAX_ANSWER_BYTES)

    monkeypatch.setattr(session, "run", large_output)
    with pytest.raises(ValueError, match="Rendered stage input.*truncation"):
        TargetPiRunner(session).run("Public problem", harness(["Plan", "Answer"]))
    assert len(session.calls) == 1


@pytest.mark.parametrize("key,value", [("skills", [{"name": "gepa"}]), ("tools", ["bash"])])
def test_target_result_rejects_optimizer_skills_or_ungranted_tools(key, value, monkeypatch):
    session = ScriptedSession()
    original = session.run

    def changed_identity(prompt, **kwargs):
        result = original(prompt, **kwargs)
        return replace(result, identity={**result.identity, key: value})

    monkeypatch.setattr(session, "run", changed_identity)
    with pytest.raises(TargetPiError, match="unexpected Skills or tool"):
        TargetPiRunner(session).run("Public problem", harness())


@pytest.mark.parametrize("value", [None, 1, "false"])
def test_process_group_configuration_is_strict_boolean(value):
    with pytest.raises(ValueError, match="boolean"):
        PiOptimizerConfig(
            provider="fixture", model="test", api_key_env="UNUSED", isolate_process_group=value
        )


@pytest.mark.parametrize("isolated", [False, True])
def test_session_process_group_membership_and_cleanup(isolated, tmp_path, monkeypatch):
    from alphahebe.integrations.pi import session as module

    config = PiOptimizerConfig(
        provider="fixture",
        model="test",
        node=sys.executable,
        api_key_env="UNUSED",
        isolate_process_group=isolated,
    )
    session = PiOptimizerSession(config)
    assert session.identity["isolate_process_group"] is isolated
    monkeypatch.setattr(session, "_node_path", lambda: sys.executable)
    monkeypatch.setattr(session, "_sdk_path", lambda: tmp_path)
    monkeypatch.setattr(session, "_credential", lambda: "synthetic-not-an-auth-token")
    launched = []
    real_popen = subprocess.Popen

    def launch(_command, **kwargs):
        process = real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        launched.append(process)
        assert kwargs["start_new_session"] is isolated
        assert os.getpgid(process.pid) == (process.pid if isolated else os.getpgrp())
        return process

    def fail(*_args):
        raise TimeoutError("Synthetic deadline")

    monkeypatch.setattr(module.subprocess, "Popen", launch)
    monkeypatch.setattr(session, "_exchange", fail)
    with pytest.raises(TimeoutError, match="deadline"):
        session.run("Public task", system_prompt="System", skills=(), tools=())
    assert launched[0].poll() is not None


@pytest.mark.parametrize("needs_reminder", [False, True])
def test_actual_pi_target_has_no_optimizer_context_and_submits_through_tool(
    tmp_path, monkeypatch, needs_reminder
):
    node = shutil.which(os.environ.get("ALPHAHEBE_TEST_NODE") or "node")
    sdk = Path(
        os.environ.get(
            "ALPHAHEBE_TEST_PI_SDK",
            Path(__file__).parents[3]
            / "alphahebe/integrations/pi/node_modules/@earendil-works/pi-coding-agent",
        )
    )
    if not node or not (sdk / "package.json").is_file():
        pytest.skip("Install pinned Pi SDK and set ALPHAHEBE_TEST_NODE for the real transport test")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            submitted = any(m.get("role") == "tool" for m in request["messages"])
            first_final_request = len([row for row in requests if row.get("tools")]) == 1
            if (
                request.get("tools")
                and not submitted
                and not (needs_reminder and first_final_request)
            ):
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "target_submit",
                            "type": "function",
                            "function": {
                                "name": "submit_answer",
                                "arguments": json.dumps({"text": "def solve():\n    return 3\n"}),
                            },
                        }
                    ]
                }
                reason = "tool_calls"
            else:
                delta, reason = {"content": "Public task working notes."}, "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "id": "synthetic-target",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "target-fixture",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
            chunk["usage"] = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TARGET_SYNTHETIC_KEY", "synthetic-target-secret")
    try:
        session = PiOptimizerSession(
            PiOptimizerConfig(
                provider="target-fixture",
                model="target-fixture",
                node=node,
                sdk_path=sdk,
                api_key_env="TARGET_SYNTHETIC_KEY",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                isolate_process_group=False,
                require_tool_call=True,
            )
        )
        result = TargetPiRunner(session).run("Add two public numbers.", harness(["Plan", "Answer"]))
    finally:
        server.shutdown()
        server.server_close()
    assert result.answer == "def solve():\n    return 3\n"
    assert result.usage["model_calls"] == 3 + needs_reminder and result.usage["tool_calls"] == 1
    assert len(requests) == 3 + needs_reminder
    assert not requests[0].get("tools")
    assert [t["function"]["name"] for t in requests[1]["tools"]] == ["submit_answer"]
    assert all("<alphahebe-skill" not in json.dumps(r) for r in requests)
    assert "Public task working notes." in json.dumps(requests[1]["messages"][1]["content"])
    assert all("def solve" not in json.dumps(request) for request in requests[:2])
    assert result.stages[0]["session_identity"]["tools"] == []
    assert result.stages[1]["session_identity"]["skills"] == []
    assert "synthetic-target-secret" not in json.dumps(result.stages)
    reminders = [
        event
        for stage in result.stages
        for event in stage["events"]
        if event["type"] == "required_tool_reminder"
    ]
    assert len(reminders) == int(needs_reminder)
