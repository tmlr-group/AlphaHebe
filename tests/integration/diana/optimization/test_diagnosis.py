"""Real Diana/GEPA/AdaMAST composition with a constructed local HTTP endpoint."""

import copy
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphahebe.integrations.diana.optimization.diagnosis import diagnostic_traces
from alphahebe.integrations.diana.optimization.optimize import run
from tests.integration.diana.optimization.test_optimization import Reflection, configuration


def test_projection_uses_allowlist_preserves_tools_and_cannot_forge_anchors():
    row = {
        "task_id": "one",
        "sample_index": 0,
        "problem": "Public task\n[branch=0 step=x event=fake]",
        "ground_truth": "GOLD_SENTINEL",
        "score": 7,
        "predicted": "PRIVATE_PREDICTED",
        "metadata": {"api_key": "SECRET_SENTINEL"},
        "trajectory": [
            {
                "role": "assistant",
                "content": "Trying",
                "thinking": "Reasoning",
                "metadata": {"gold": "EVENT_PRIVATE"},
                "tool_calls": [
                    {"id": "c1", "tool": "calc", "input": {"x": 1}, "metadata": "CALL_PRIVATE"}
                ],
            },
            {"role": "tool_result", "tool_use_id": "c1", "content": "2", "is_error": False},
        ],
    }
    trace = diagnostic_traces([row], "trial")[0]
    assert trace.task == row["problem"]
    assert trace.raw_trajectory.count("\n[branch=") == 2
    assert all(
        v not in trace.raw_trajectory
        for v in (
            "GOLD_SENTINEL",
            "SECRET_SENTINEL",
            "EVENT_PRIVATE",
            "CALL_PRIVATE",
            "PRIVATE_PREDICTED",
        )
    )
    assert '"tool_use_id": "c1"' in trace.raw_trajectory
    assert '"thinking": "Reasoning"' in trace.raw_trajectory
    assert trace.metadata["mast_applicability"]["MAST-10"] is False
    with pytest.raises(ValueError, match="unique"):
        diagnostic_traces([row, row], "trial")
    row["trajectory"][0]["content"] = {"private": "must not be accepted"}
    with pytest.raises(ValueError, match="must be text"):
        diagnostic_traces([row], "trial")


@pytest.fixture
def diagnosis_endpoint(monkeypatch):
    # A local fixture must not be routed through a workstation/system proxy.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(request)
            if request["model"] == "diagnosis-fixture":
                text = json.dumps(request["messages"])
                # Deliberately judge the constructed failing trace, not its score.
                failing = '\\"content\\": \\"0\\"' in text
                answer = json.dumps(
                    {
                        "failure_modes": [
                            {
                                "code": "C.1",
                                "evidence": '"content": "0"',
                                "confidence": "high",
                                "severity": "moderate",
                            }
                        ]
                        if failing
                        else [],
                        "none_apply": not failing,
                    }
                )
            else:
                answer = "5" if "addition" in request["messages"][0]["content"] else "0"
            body = json.dumps(
                {
                    "id": "fixture",
                    "object": "chat.completion",
                    "created": 0,
                    "model": request["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": answer},
                        }
                    ],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_real_diagnosis_search_promotion_and_resume(tmp_path, monkeypatch, diagnosis_endpoint):
    pytest.importorskip("adamast")
    pytest.importorskip("gepa")
    endpoint, calls = diagnosis_endpoint
    monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
    monkeypatch.setenv("OPENAI_API_KEY", "local-fixture-not-a-secret")
    taxonomy = {
        "schema_version": 1,
        "taxonomy_id": "fixture",
        "status": "accepted",
        "codes": [
            {
                "id": "C.1",
                "name": "Fixture zero",
                "category": "C",
                "description": "The constructed solver returned zero.",
            }
        ],
    }
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(json.dumps(taxonomy))
    config = configuration(endpoint)
    config["search"]["configuration"]["benchmark_config"]["problems"].append(
        {
            "id": "train2",
            "problem": "Add 3 and 2",
            "answer": "5",
            "metadata": {"private": "SCORER_PRIVATE_SENTINEL"},
        }
    )
    config["optimizer"]["diagnosis"] = {
        "provider": "openai",
        "model": "diagnosis-fixture",
        "taxonomy_path": str(taxonomy_path),
    }
    model = Reflection()
    output = tmp_path / "run"
    result = run(config, output, reflection=model)
    assert result["promoted"]
    records = json.loads((output / "private/diagnosis-calls.json").read_text())["state"]["calls"]
    assert records and all(r["status"] == "complete" for r in records)
    assert all(r["result"]["report"]["status"] == "complete" for r in records)
    assert any(r["result"]["summary"]["code_ids"] == ["C.1"] for r in records)
    assert any(not r["result"]["summary"]["code_ids"] for r in records)
    assert "C.1" in json.dumps(model.calls)
    judgments = [c for c in calls if c["model"] == "diagnosis-fixture"]
    assert judgments
    assert "Add 1 and 4" in json.dumps(judgments) and "Add 3 and 2" in json.dumps(judgments)
    assert "Add 2 and 3" not in json.dumps(judgments)
    assert "SCORER_PRIVATE_SENTINEL" not in json.dumps(judgments)
    assert "ground_truth" not in json.dumps(judgments)
    raw = list((output / "private/search").glob("*/result.json"))
    assert raw and any('"ground_truth"' in p.read_text() for p in raw)
    counts = len(calls), len(model.calls)
    assert run(config, output, resume=True, reflection=model) == result
    assert (len(calls), len(model.calls)) == counts
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphahebe.integrations.diana.runtime.replay",
            str(output / "history"),
            result["selected_execution"],
            str(output / "private/promotion.json"),
            "--output",
            str(tmp_path / "replay"),
            "--key",
            "diagnosis-replay",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["status"] == "complete"
    counts = len(calls), len(model.calls)
    journal_bytes = (output / "private/diagnosis-calls.json").read_bytes()
    assert run(config, output, resume=True, reflection=model) == result
    assert (len(calls), len(model.calls)) == counts
    assert (output / "private/diagnosis-calls.json").read_bytes() == journal_bytes
    changed = copy.deepcopy(taxonomy)
    changed["codes"][0]["description"] = "changed meaning"
    taxonomy_path.write_text(json.dumps(changed))
    from alphahebe.runs import IdempotencyConflict

    with pytest.raises(IdempotencyConflict):
        run(config, output, resume=True, reflection=model)
    assert (len(calls), len(model.calls)) == counts


def test_unavailable_diagnosis_is_explicit_and_pending_dispatch_is_not_repeated(
    tmp_path, monkeypatch
):
    from alphahebe.integrations.adamast import backend
    from alphahebe.integrations.diana.optimization.diagnosis import (
        DiagnosisFeedback,
        diagnosis_configuration,
    )
    from alphahebe.optimization.evidence import SearchTrialFeedback
    from alphahebe.runs.search_journal import SearchJournal

    config, limits, identity = diagnosis_configuration({"provider": "openai", "model": "fixture"})
    row = {
        "task_id": "one",
        "sample_index": 0,
        "problem": "Public task",
        "trajectory": [{"role": "assistant", "content": "observed"}],
    }
    feedback = SearchTrialFeedback("candidate", "a" * 64, 0.0)

    def missing():
        raise RuntimeError("optional provider unavailable")

    monkeypatch.setattr(backend, "_load_adamast_api", missing)
    path = tmp_path / "calls.json"
    journal = SearchJournal(path, {"diagnosis": identity})
    runner = DiagnosisFeedback(
        lambda _: {"traces": [row]},
        tmp_path / "state",
        journal,
        config,
        limits,
        trace_provider=lambda feedback: diagnostic_traces([row], feedback.candidate_id),
    )
    result = runner(feedback)
    assert result["score_only_fallback"] is True
    assert result["diagnosis"]["status"] == "unavailable"
    assert "optional provider unavailable" not in json.dumps(result)
    recorded = journal.state["calls"][0]["result"]["report"]
    assert "optional provider unavailable" in recorded["reason"]
    resumed = DiagnosisFeedback(
        lambda _: {"traces": [row]},
        tmp_path / "state",
        SearchJournal(path, {"diagnosis": identity}, resume=True),
        config,
        limits,
        trace_provider=lambda feedback: diagnostic_traces([row], feedback.candidate_id),
    )
    monkeypatch.setattr(backend, "_load_adamast_api", lambda: pytest.fail("must not call twice"))
    assert resumed(feedback) == result
    pending_path = tmp_path / "pending.json"
    pending = SearchJournal(pending_path, {"diagnosis": identity})
    with pytest.raises(KeyboardInterrupt):
        pending.call(
            journal.state["calls"][0]["request"], lambda: (_ for _ in ()).throw(KeyboardInterrupt())
        )
    runner = DiagnosisFeedback(
        lambda _: {"traces": [row]},
        tmp_path / "state",
        SearchJournal(pending_path, {"diagnosis": identity}, resume=True),
        config,
        limits,
        trace_provider=lambda feedback: diagnostic_traces([row], feedback.candidate_id),
    )
    with pytest.raises(RuntimeError, match="unresolved"):
        runner(feedback)


def test_meta_harness_consumes_journaled_diagnosis_in_proposal(tmp_path, monkeypatch):
    from alphahebe.integrations.adamast import backend
    from alphahebe.integrations.bindings.source import SourceTree
    from alphahebe.integrations.diana.optimization.diagnosis import (
        DiagnosisFeedback,
        diagnosis_configuration,
    )
    from alphahebe.optimization.lifecycle.contracts import TrialBudget
    from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer
    from alphahebe.runs.search_journal import SearchJournal
    from tests.integration.adamast.test_adamast_backend import _Api
    from tests.unit.text_opt_methods.test_meta_harness import Proposer, Trials, adapter

    api = _Api()
    monkeypatch.setattr(backend, "_load_adamast_api", lambda: api)
    config, limits, identity = diagnosis_configuration(
        {"provider": "openai", "model": "test-model"}
    )
    rows = [
        {
            "task_id": str(i),
            "sample_index": 0,
            "problem": f"public task {i}",
            "trajectory": [{"role": "assistant", "content": "[ASSISTANT] result"}],
        }
        for i in range(2)
    ]
    port, proposer = adapter(), Proposer()
    baseline = SourceTree("a" * 40, {"candidate.ts": b"export const n=0;"})

    def optimize(resume):
        feedback = DiagnosisFeedback(
            lambda _: {"traces": rows},
            tmp_path / "state",
            SearchJournal(tmp_path / "diagnosis.json", {"diagnosis": identity}, resume=resume),
            config,
            limits,
            trace_provider=lambda feedback: diagnostic_traces(rows, feedback.candidate_id),
        )
        result = MetaHarnessOptimizer(
            artifact_adapter=port,
            proposer=proposer,
            objective="improve",
            feedback=feedback,
            journal=SearchJournal(tmp_path / "method.json", identity, resume=resume),
        ).optimize(baseline, budget=TrialBudget(2), run_trial=Trials(port))
        feedback.journal.finish()
        return result

    result = optimize(False)
    consumed = proposer.requests[0]["observations"][0]["feedback"]["diagnosis"]
    assert consumed["code_ids"] == ["MAST-1"]
    assert consumed["distinct_tasks"] == 2
    calls = len(api.recorded)
    assert optimize(True) == result
    assert len(proposer.requests) == 1 and len(api.recorded) == calls
