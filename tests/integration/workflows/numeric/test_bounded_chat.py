"""Configured HTTP transport and isolated workers; constructed responses, no LLM."""

import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig
from alphahebe.optimization.lifecycle.contracts.improvement import (
    ImprovementBudget,
    ImprovementPlan,
    ValidationPlan,
)
from alphahebe.runs import RunRepository
from alphahebe.workflows.numeric.adaptive import NumericImprovementJobs
from alphahebe.workflows.numeric.campaign import read_numeric_campaign, run_numeric_campaign
from alphahebe.workflows.numeric.jobs import NumericJobs
from alphahebe.workflows.numeric.objective import configuration_adapter


def optimizer_flow():
    yield "evaluate_candidate", {"candidate_id": "baseline"}
    step = yield "begin_parent_iteration", {"parent_id": "baseline"}
    diagnosis = yield (
        "record_diagnosis",
        {
            "candidate_id": "baseline",
            "evidence_ids": step["evidence"]["evidence_ids"],
            "finding": "Measured baseline distance",
            "hypothesis": "Use the public target",
            "proposed_change": "Change x",
            "validation_plan": "Measure the raw objective",
        },
    )

    def files(x):
        return {
            "agent.json": json.dumps({"name": "numeric-demo", "version": "1", "config": {"x": x}})
        }

    candidate = yield (
        "propose_candidate",
        {
            "parent_id": "baseline",
            "files": files(2),
            "diagnosis_id": diagnosis["diagnosis_id"],
            "rationale": "Measured hypothesis",
        },
    )
    yield "evaluate_candidate", {"candidate_id": candidate["candidate_id"]}
    for x in (3, 4):
        candidate = yield (
            "revise_candidate",
            {
                "candidate_id": candidate["candidate_id"],
                "files": files(x),
                "rationale": "Measured revision",
            },
        )
        yield "evaluate_candidate", {"candidate_id": candidate["candidate_id"]}
    stopped = yield "begin_iteration", {}
    assert stopped["reason"] == "max_iterations"
    return "done"


def decision_flow(observed):
    before = yield "observe", {}
    assert before["measured"] == {"objective": 14}
    yield "capabilities", {}
    submitted = yield (
        "submit",
        {
            "plan": {
                "action": "improve_harness",
                "parent_version_id": before["target_version_id"],
                "rationale": "Compare the measured objective",
                "method": "numeric-configuration",
                "evidence_refs": [before["target_version_id"]],
                "configuration": {"seed": 0, "timeout_seconds": 45},
                "budget": {
                    "improver_calls": 1,
                    "optimizer_calls": 1,
                    "wall_seconds": 45,
                    "target_measurements": 9,
                    "training_steps": 0,
                },
                "validation": {
                    "measurement": "objective",
                    "criteria": {"direction": "minimize", "comparison": "strict"},
                },
            }
        },
    )
    assert submitted.get("error") is None, submitted
    status = yield "status", {"job_id": submitted["job_id"]}
    assert status["status"] == "succeeded", status
    after = yield "observe", {}
    assert after["measured"] == {"objective": 10}
    assert before["target_version_id"] != after["target_version_id"]
    observed.append((before, status, after))
    return json.dumps(
        {"action": "retain", "rationale": "Read back the real result", "evidence_refs": []}
    )


@pytest.fixture
def transport(tmp_path, request):
    pytest.importorskip("transformers", reason="Optional bounded-chat tokenizer is not installed")
    pytest.importorskip("jsonschema", reason="Optional bounded-chat validator is not installed")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]"))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]")
    tokenizer.chat_template = "{{ messages | tojson }} {{ tools | tojson }} assistant"
    if getattr(request, "param", False):
        # Exhaust the first context after the measured draft; the next segment
        # inherits real controller progress and uses the same persisted budgets.
        tokenizer.chat_template += (
            "{% if tools | length == 14 and messages | length >= 12 and "
            "'<continuation-state>' not in messages[1].content %}"
            "{{ ' [UNK]' * 9000 }}{% endif %}"
        )
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    requests, errors, observed = [], [], []
    flows = {"optimizer": optimizer_flow(), "decision": decision_flow(observed)}
    started = set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                profile = self.path.split("/")[1]
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((profile, request))
                assert self.path == f"/{profile}/v1/chat/completions"
                assert request["model"] == "constructed-native-fixture"
                assert request["max_tokens"] <= 1024
                if profile == "optimizer":
                    assert len(request["tools"]) == 14
                    assert "<alphahebe-skill" in request["messages"][0]["content"]
                messages = json.loads(json.dumps(request["messages"]))
                for message in messages:
                    for call in message.get("tool_calls") or []:
                        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                ids = tokenizer.apply_chat_template(
                    messages,
                    tools=request["tools"],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if hasattr(ids, "keys"):
                    ids = ids["input_ids"]
                assert len(ids) + request["max_tokens"] <= 8192
                flow = flows[profile]
                try:
                    if profile not in started:
                        started.add(profile)
                        name, args = next(flow)
                    elif profile == "optimizer" and request["messages"][-1]["role"] == "user":
                        # The draft evaluation result was consumed by the
                        # controller before rollover. This generator ignores it.
                        name, args = flow.send(None)
                    else:
                        name, args = flow.send(json.loads(request["messages"][-1]["content"]))
                    message = {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{len(requests)}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }
                        ],
                    }
                    finish = "tool_calls"
                except StopIteration as end:
                    message, finish = {"content": end.value}, "stop"
                payload = json.dumps(
                    {
                        "model": request["model"],
                        "prompt_token_ids": ids,
                        "usage": {
                            "prompt_tokens": len(ids),
                            "completion_tokens": 2,
                            "total_tokens": len(ids) + 2,
                        },
                        "choices": [
                            {
                                "token_ids": [0, 1],
                                "logprobs": {"content": [{"logprob": -1}, {"logprob": -1}]},
                                "finish_reason": finish,
                                "message": message,
                            }
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as error:
                errors.append(repr(error))
                (tmp_path / "transport-errors.json").write_text(json.dumps(errors))
                self.send_error(500)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = ChatOptimizerConfig(
        model="constructed-native-fixture",
        base_url=f"http://127.0.0.1:{server.server_port}/optimizer/v1",
        tokenizer_path=tmp_path / "tokenizer",
        context_window=8192,
        timeout_seconds=45,
    )
    try:
        yield config, requests, errors, observed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.mark.parametrize("profile", ["fixed", "adaptive"])
@pytest.mark.parametrize("transport", [False, True], indirect=True, ids=["single", "rollover"])
def test_configured_http_sessions_and_real_isolated_worker(tmp_path, transport, profile):
    optimizer, requests, errors, observed = transport
    repository = RunRepository(tmp_path / "history")
    repository.create_run("campaign", {})
    adapter = configuration_adapter(repository, "campaign")
    parent = adapter.seed({"name": "numeric-demo", "version": "1", "config": {"x": 0}})
    budget = ImprovementBudget(
        improver_calls=1,
        optimizer_calls=1,
        wall_seconds=45,
        target_measurements=9,
        training_steps=0,
    )
    if profile == "fixed":
        jobs = NumericJobs(repository, tmp_path / "jobs")
        store = NumericImprovementJobs(jobs, optimizer)
        plan = ImprovementPlan(
            parent.version_id,
            "improve_harness",
            "Constructed transport qualification",
            evidence_refs=(parent.artifact_ref,),
            method="numeric-configuration",
            configuration={"seed": 0, "timeout_seconds": 45},
            budget=budget,
            validation=ValidationPlan(
                "objective", {"direction": "minimize", "comparison": "strict"}
            ),
        )
        store.submit(plan, "fixed", "campaign")
        try:
            deadline = time.monotonic() + 50
            while (job := jobs.status("fixed")).state not in {
                "succeeded",
                "failed",
                "cancelled",
                "uncertain",
            }:
                assert time.monotonic() < deadline, job
                time.sleep(0.02)
            assert job.state == "succeeded", (job.error, errors)
            assert job.cleanup_confirmed
            receipt = jobs.result("fixed")
            assert receipt["usage"]["optimizer_calls"] == 1
            assert receipt["usage"]["improver_calls"] == 1
            assert receipt["usage"]["target_measurements"] == 9
            assert receipt["result"]["search_score"] == 10
            assert receipt["result"]["acceptance"]["status"] == "passed"
            count = len(requests)
            assert store.submit(plan, "fixed", "campaign") == store.status("fixed")
            assert len(requests) == count
        finally:
            jobs.cancel("fixed")
    else:
        decision = replace(
            optimizer, base_url=optimizer.base_url.replace("/optimizer/", "/decision/")
        )
        result = run_numeric_campaign(
            repository,
            "campaign",
            parent.version_id,
            optimizer=optimizer,
            decision=decision,
            output=tmp_path / "campaign",
            # The outer campaign also pays for initial measurement and decision
            # transport, so its total must exceed the explicit 45-second job.
            budget=replace(budget, improver_calls=2, target_measurements=10, wall_seconds=60),
        )
        assert result["observation"]["measured"] == {"objective": 10}
        assert len(observed) == len(result["jobs"]) == 1
        assert result["jobs"][0]["cleanup_confirmed"]
        count = len(requests)
        assert read_numeric_campaign(tmp_path / "campaign")["terminal"]["observation"][
            "measured"
        ] == {"objective": 10}
        assert len(requests) == count
    assert not errors
    search = json.loads(next(tmp_path.rglob("search-result.json")).read_text())
    assert len(search["sessions"]) >= 1
    assert search["session_restarts"] == {"count": 0, "scope": "current_controller_invocation"}
    if "<continuation-state>" in str(requests):
        assert len(search["sessions"]) == 2
    assert 1 <= sum(p == "optimizer" for p, _ in requests) <= 48
