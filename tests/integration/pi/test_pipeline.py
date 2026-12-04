"""Actual Pi transport composes source execution, protected promotion and recovery.

The local provider emits constructed tool choices. The source evaluator executes
the candidate and checks geometry; this does not measure model capability or run
the official packing benchmark, Docker, a paid endpoint or a GPU.
"""

from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml

from alphahebe.integrations.pi import PiOptimizerSession, PiSessionError
from alphahebe.runs import RunRepository
from alphahebe.workflows.fixed.runtime import run_pipeline
from tests.integration.pi.test_session import real_pi as real_pi
from tests.integration.workflows.fixed.test_numeric_source import PackingExecutor, packing_source


def _tool_result(message):
    content = message["content"]
    if isinstance(content, list):
        content = "".join(item.get("text", "") for item in content)
    return json.loads(content)


@pytest.fixture
def pipeline_provider():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            results = {
                message["tool_call_id"]: _tool_result(message)
                for message in request["messages"]
                if message.get("role") == "tool"
            }
            # Resume can repeat transport turns. Advance by delivered tool results,
            # rather than by requests, and cite the actual controller evidence.
            index = len(results)
            evidence_ids = results["pipeline-2"]["evidence"]["evidence_ids"] if index == 3 else []
            steps = [
                ("read_state", {}),
                ("evaluate_candidate", {"candidate_id": "baseline"}),
                ("begin_parent_iteration", {"parent_id": "baseline"}),
                (
                    "record_diagnosis",
                    {
                        "candidate_id": "baseline",
                        "evidence_ids": evidence_ids,
                        "finding": "Measured circle radii leave feasible space.",
                        "hypothesis": "A larger radius increases the verified sum.",
                        "proposed_change": "Increase grid radii from 0.04 to 0.08.",
                        "validation_plan": "Execute source and independently check geometry.",
                    },
                ),
                (
                    "propose_candidate",
                    {
                        "parent_id": "baseline",
                        "diagnosis_id": "diagnosis-0001",
                        "files": {"solver.py": packing_source(0.08)},
                        "rationale": "Measured baseline permits larger circles",
                    },
                ),
                ("evaluate_candidate", {"candidate_id": "candidate-0001"}),
                ("begin_parent_iteration", {"parent_id": "candidate-0001"}),
            ]
            if index < len(steps):
                name, arguments = steps[index]
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"pipeline-{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ]
                }
                finish = "tool_calls"
            else:
                delta, finish = {"content": "Measured source change completed."}, "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "id": f"pipeline-response-{len(requests)}",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "constructed-pipeline",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish}]
            chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_pi_pipeline_recovers_source_measurement_then_promotes(
    real_pi, pipeline_provider, tmp_path, monkeypatch
):
    node, sdk = real_pi
    url, requests = pipeline_provider
    monkeypatch.setenv("HEBE_PIPELINE_TEST_KEY", "synthetic-pipeline-secret")
    monkeypatch.setattr(PackingExecutor, "calls", [])
    active = tmp_path / "active"
    active.mkdir()
    baseline = packing_source(0.04)
    (active / "solver.py").write_text(baseline)

    def git(*parts):
        return subprocess.check_output(["git", "-C", str(active), *parts], text=True).strip()

    git("init", "-q")
    git("add", "solver.py")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "seed",
    )
    executor = {
        "factory": f"{PackingExecutor.__module__}:PackingExecutor",
        "inject": {
            "envelope": "envelope",
            "materializer": "materializer",
            "output_root": "output_root",
        },
    }

    def leaf(benchmark):
        return {
            "envelope": {
                "configuration": {"benchmark_name": benchmark, "scorer_name": "sum-radii"}
            },
            "executor": executor,
        }

    output = tmp_path / "run"
    data = {
        "schema": "alphahebe.pipeline.v1",
        "run": {"id": "real-pi-numeric", "output": str(output)},
        "models": {
            "optimizer": {
                "provider": "synthetic-pipeline",
                "model": "constructed-pipeline",
                "api_key_env": "HEBE_PIPELINE_TEST_KEY",
                "node": node,
                "sdk_path": str(sdk),
                "base_url": url,
                "timeout_seconds": 60,
            }
        },
        "task": {
            "adapter": "diana",
            "objective": "Increase the verified radius sum of 26 circles.",
            "options": {
                "splits": {
                    "train": {"packing": leaf("constructed-search-packing")},
                    "selection": {"packing": leaf("constructed-search-packing")},
                },
                "promotion": leaf("private-heldout-packing-7f62"),
            },
        },
        "candidate": {
            "kind": "source",
            "options": {
                "setup": {
                    "factory": "alphahebe.workflows.fixed.tasks.diana:source_candidate",
                    "kwargs": {
                        "workspace": str(active),
                        "revision": git("rev-parse", "HEAD"),
                        "mutable_files": ["solver.py"],
                    },
                    "inject": {
                        "repository": "repository",
                        "run_id": "run_id",
                        "output": "output",
                        "resume": "resume",
                    },
                }
            },
        },
        "search": {
            "method": "meta-harness",
            "iterations": 1,
            "max_trials": 4,
            "session_retry_limit": 0,
            "revision": {"strategy": "sequential-repair", "max_revisions": 0},
            "scoring": {"quality_direction": "maximize"},
            "batches": {"reflection_size": 1, "extra_size": 0, "use_merge": False},
        },
        "acceptance": {"promotion": "independent"},
    }
    config = tmp_path / "pipeline.yaml"
    config.write_text(yaml.safe_dump(data))
    run_durable = PiOptimizerSession.run_durable
    interrupted = False

    def interrupt_after_receipt(self, *args, **kwargs):
        sink = kwargs["on_checkpoint"]

        def save(snapshot):
            nonlocal interrupted
            sink(snapshot)
            if not interrupted and any(
                row.get("name") == "evaluate_candidate"
                and row.get("arguments") == {"candidate_id": "baseline"}
                and "result" in row
                for row in snapshot.get("tool_receipts", [])
            ):
                interrupted = True
                raise RuntimeError("Synthetic interruption after durable baseline receipt")

        kwargs["on_checkpoint"] = save
        return run_durable(self, *args, **kwargs)

    monkeypatch.setattr(PiOptimizerSession, "run_durable", interrupt_after_receipt)
    with pytest.raises(PiSessionError, match="RuntimeError"):
        run_pipeline(config)
    assert interrupted
    assert PackingExecutor.calls == [("constructed-search-packing", pytest.approx(1.01))]
    assert not (output / "result.json").exists()
    checkpoint = json.loads((output / "private/search.checkpoint.json").read_text())["state"]
    assert any(
        operation["request"]
        == {
            "name": "evaluate_candidate",
            "arguments": {"candidate_id": "baseline"},
        }
        and operation["status"] == "complete"
        for operation in checkpoint["operations"]
    )

    data["run"]["resume"] = True
    config.write_text(yaml.safe_dump(data))
    result = run_pipeline(config)
    assert result["selected"] == "candidate-0001"
    assert result["search_score"] == pytest.approx(2.01)
    assert result["acceptance"]["promoted"]
    assert result["acceptance"]["before"] == pytest.approx(1.01)
    assert result["acceptance"]["after"] == pytest.approx(2.01)
    assert result["trials_used"] == 4
    # Four search calls include the already-paid first baseline; promotion adds
    # two separate measurements only after the actual Pi session has returned.
    assert len(PackingExecutor.calls) == 6
    assert PackingExecutor.calls[-2:] == [
        ("private-heldout-packing-7f62", pytest.approx(1.01)),
        ("private-heldout-packing-7f62", pytest.approx(2.01)),
    ]
    executions = RunRepository(output / "history").list_executions("real-pi-numeric")
    assert len(executions) == 6 and all(row.status == "complete" for row in executions)
    assert sum(row.envelope["authority"] == "promotion" for row in executions) == 2
    assert (active / "solver.py").read_text() == baseline
    assert git("status", "--porcelain") == ""
    assert "private-heldout-packing-7f62" not in json.dumps(requests)
    assert "synthetic-pipeline-secret" not in json.dumps(requests)

    spent = list(PackingExecutor.calls)
    model_calls = len(requests)
    assert run_pipeline(config) == result
    assert PackingExecutor.calls == spent and len(requests) == model_calls
