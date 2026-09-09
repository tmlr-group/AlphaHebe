"""Real AlphaDiana Runner/scorer with a deterministic local model endpoint."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphahebe.artifacts import PromptCandidateProposal, PromptPatch, RolePromptTarget
from alphahebe.artifacts.prompt.proposal import text_digest
from alphahebe.control import PromptOptimizationController
from alphahebe.control.recording import RepositoryEvidenceCollector
from alphahebe.integrations.diana.artifacts import (
    ConfigurationArtifactAdapter,
    DianaAgentConfigCodec,
)
from alphahebe.integrations.diana.execution import (
    DianaEvidenceCollector,
    DianaExecutor,
    EvaluationEnvelope,
)
from alphahebe.integrations.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.runs import RunRepository


@pytest.fixture
def model_endpoint():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if request["model"] == "judge-fixture":
                answer = '{"correct": true, "rationale": "equivalent"}'
            elif "equivalent" in request["messages"][0]["content"]:
                answer = "50 percent"
            else:
                answer = "5" if "addition" in request["messages"][0]["content"] else "0"
            content = json.dumps(
                {
                    "id": "fixture",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "deterministic-fixture",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": answer},
                        }
                    ],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def material(endpoint, prompt="Return zero"):
    return {
        "name": "direct_llm",
        "version": "fixture-model-v1",
        "config": {
            "model": "deterministic-fixture",
            "api_base": endpoint,
            "system_prompt": prompt,
            "temperature": 0,
            "stream": False,
            "max_tokens": 16,
            "capture_logprobs": False,
        },
    }


def envelope():
    return EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [
                    {
                        "id": "heldout-add",
                        "problem": "Compute 2 + 3.",
                        "answer": "5",
                    }
                ]
            },
            "task_retries": 0,
            "num_samples": 1,
        }
    )


def test_actual_diana_runtime_and_protected_prompt_promotion(
    tmp_path,
    model_endpoint,
    verify_fresh_history,
):
    endpoint, requests = model_endpoint
    repository = RunRepository(tmp_path / "history")
    repository.create_run("demo", {"kind": "constructed-offline-fixture"})
    slot = ConfigSelector(("config", "system_prompt"))
    adapter = ConfigurationArtifactAdapter(
        repository,
        "demo",
        policy=StructuredMutationPolicy(frozenset({slot})),
        prompt_slots={"solver": slot},
    )
    baseline = adapter.seed(material(endpoint))
    evaluator = DianaExecutor(tmp_path / "private", envelope())
    collector = RepositoryEvidenceCollector(
        DianaEvidenceCollector(repository, evaluator),
        repository,
        run_id="demo",
        authority="promotion",
        envelope=evaluator.identity,
    )

    class Method:
        target = RolePromptTarget("solver")

        def propose(self, incumbent):
            return PromptCandidateProposal(
                PromptPatch(
                    self.target,
                    text_digest(incumbent),
                    "Perform addition",
                    "fixture-proposal",
                )
            )

    result = PromptOptimizationController(
        Method(),
        adapter,
        promotion_collector=collector,
        repository=repository,
        run_id="demo",
    ).run(baseline)
    assert result.promoted, result.to_record()
    assert result.incumbent.score == 0 and result.candidate.score == 1
    assert result.candidate.cost.prompt_tokens == 7
    repository.record_promotion(
        run_id="demo",
        incumbent_execution_id=collector.execution_id_for("incumbent"),
        candidate_execution_id=collector.execution_id_for("candidate"),
        selected_version_id=result.selected_version.version_id,
        outcome="promoted",
        reason=result.reason,
        idempotency_key="decision",
    )
    assert len(repository.list_versions("demo")) == 2
    assert len(repository.list_executions("demo")) == 2
    assert len(repository.list_promotions("demo")) == 1
    assert len(requests) == 2
    assert all("ground_truth" not in json.dumps(request) for request in requests)
    assert not list((tmp_path / "private").rglob("request.json"))
    verify_fresh_history(repository, "demo", envelope())
    assert len(requests) == 4


def test_config_codec_rejects_credentials():
    config = material("https://example.invalid/v1")
    config["config"]["api_key"] = "should-never-be-stored"
    with pytest.raises(ValueError, match="credentials"):
        DianaAgentConfigCodec().dump(config)


def test_scorer_credentials_reach_only_the_private_worker(tmp_path, model_endpoint, monkeypatch):
    endpoint, requests = model_endpoint
    monkeypatch.setenv("HLE_JUDGE_KEY", "private-judge-key")
    evaluation = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "hle_verified",
            "benchmark_config": {
                "problems": [
                    {
                        "id": "equivalence",
                        "problem": "Express one half as a percentage.",
                        "answer": "0.5",
                    }
                ]
            },
            "scorer_config": {
                "api_base": endpoint,
                "judge_model": "judge-fixture",
            },
            "task_retries": 0,
        },
        imports=("alphahebe.integrations.diana.benchmarks.hle_verified",),
        scorer_credential_env={"api_key": "HLE_JUDGE_KEY"},
    )
    executor = DianaExecutor(tmp_path / "private", evaluation)
    result = executor.execute(
        DianaAgentConfigCodec().dump(material(endpoint, "Return equivalent")),
        candidate_id="candidate",
    )
    assert result.status == "complete" and result.score == 1.0
    assert len(requests) == 2
    assert requests[1]["model"] == "judge-fixture"
    assert not list((tmp_path / "private").rglob("request.json"))
    persisted = "".join(
        path.read_text(errors="replace")
        for path in (tmp_path / "private").rglob("*")
        if path.is_file()
    )
    assert "private-judge-key" not in persisted
