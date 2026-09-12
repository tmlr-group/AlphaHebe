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


@pytest.mark.parametrize("requested_timeout", [None, 60.0, 180.0])
def test_private_capture_and_narrow_evaluation_share_bounded_worker(
    tmp_path, model_endpoint, monkeypatch, requested_timeout
):
    """Training capture retains private records without widening ordinary evidence."""
    import subprocess
    from dataclasses import asdict

    from alphahebe.evidence import ExecutionEvidence

    endpoint, requests = model_endpoint
    config = material(endpoint, "Perform addition")
    payload = DianaAgentConfigCodec().dump(config)
    executor = DianaExecutor(tmp_path / "capture", envelope())
    identity = json.loads(json.dumps(executor.identity))
    timeouts = []
    original_wait = subprocess.Popen.wait

    def observe_wait(process, timeout=None):
        if timeout is not None and "alphahebe.integrations.diana.worker" in process.args:
            timeouts.append(timeout)
        return original_wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", observe_wait)
    captured, private_result = executor._run_material(
        payload, config, candidate_id="training", timeout_s=requested_timeout
    )
    assert captured.status == "complete", captured.error
    assert captured.score == 1
    assert private_result["records"][0]["task_id"] == "heldout-add"
    assert "ground_truth" in private_result["records"][0]
    assert len(timeouts) == 1
    cap = min(executor.envelope.timeout_seconds, requested_timeout or float("inf"))
    assert 0 < timeouts[0] <= cap

    ordinary = executor._execute_material(
        payload, material(endpoint, "Perform addition"), candidate_id="ordinary", timeout_s=90
    )
    assert isinstance(ordinary, ExecutionEvidence)
    assert ordinary.status == "complete", ordinary.error
    assert ordinary.score == captured.score
    assert "ground_truth" not in json.dumps(asdict(ordinary))
    assert "records" not in asdict(ordinary)
    assert len(timeouts) == 2 and 0 < timeouts[1] <= 90
    assert len(requests) == 2
    assert executor.identity == identity
    assert not list(executor.root.rglob("request.json"))


@pytest.mark.parametrize("trial_timeout,envelope_timeout", [(60.0, 120.0), (120.0, 60.0)])
def test_search_deadline_reaches_live_worker_and_terminal_failure_resumes_without_call(
    tmp_path, monkeypatch, trial_timeout, envelope_timeout
):
    """Force timeout only after the real Diana worker reaches a blocked model call."""
    import subprocess
    from dataclasses import replace
    from types import SimpleNamespace

    import alphahebe._internal.deadline as deadlines
    from alphahebe.control.controller import _MeteredSearchTrials
    from alphahebe.control.resuming import JournalEvidenceCollector
    from alphahebe.runs.search_journal import SearchJournal
    from alphahebe.search import TrialBudget

    arrived, release = threading.Event(), threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            arrived.set()
            release.wait(60)
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    repository = RunRepository(tmp_path / "history")
    repository.create_run("deadline", {})
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "system_prompt"))}))
    adapter = ConfigurationArtifactAdapter(repository, "deadline", policy=policy)
    config = material(f"http://127.0.0.1:{server.server_port}/v1")
    baseline = adapter.seed(config)
    clock = [0.0]
    monkeypatch.setattr(deadlines, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    original_materialize = adapter.materialize_workflow

    def prepare(*args, **kwargs):
        clock[0] += 7.0  # Deterministically charge artifact preparation to the budget.
        return original_materialize(*args, **kwargs)

    monkeypatch.setattr(adapter, "materialize_workflow", prepare)
    executor = DianaExecutor(
        tmp_path / "private", replace(envelope(), timeout_seconds=envelope_timeout)
    )
    identity = json.loads(json.dumps(executor.identity))
    recorded = RepositoryEvidenceCollector(
        DianaEvidenceCollector(repository, executor),
        repository,
        run_id="deadline",
        authority="search",
        envelope=identity,
    )
    journal_path = tmp_path / "journal.json"
    original_wait = subprocess.Popen.wait
    workers = []

    def expire_after_model_call(process, timeout=None):
        if timeout is not None and "alphahebe.integrations.diana.worker" in process.args:
            workers.append(process)
            assert 0 < timeout <= min(trial_timeout - 7.0, envelope_timeout)
            assert arrived.wait(45), "Real worker never reached the model endpoint"
            raise subprocess.TimeoutExpired(process.args, timeout)
        return original_wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", expire_after_model_call)

    def runner(resume=False):
        collector = JournalEvidenceCollector(
            recorded,
            SearchJournal(journal_path, identity, resume=resume),
            repository,
            "deadline",
            "search",
        )
        return _MeteredSearchTrials(
            incumbent_version=baseline,
            incumbent_config=config,
            adapter=adapter,
            search_collector=collector,
            budget=TrialBudget(1),
            mutation_policy=policy,
        )

    try:
        with pytest.raises(ValueError, match="TimeoutExpired") as failed:
            runner().run(config, candidate_id="bounded", timeout_s=trial_timeout)
        assert len(workers) == 1 and workers[0].poll() is not None
        execution = repository.list_executions("deadline")[0]
        assert execution.status == "failed"
        assert execution.envelope["timeout_seconds"] == envelope_timeout
        metadata = json.loads(next((tmp_path / "private").glob("*/execution.json")).read_text())
        assert 0 < metadata["worker_timeout_seconds"] <= min(trial_timeout - 7.0, envelope_timeout)
        assert executor.identity == identity
        saved = journal_path.read_bytes()
        with pytest.raises(ValueError, match="TimeoutExpired") as replayed:
            runner(True).run(config, candidate_id="bounded", timeout_s=trial_timeout / 2)
        assert str(replayed.value) == str(failed.value)
        assert len(workers) == 1
        assert journal_path.read_bytes() == saved
        assert not list((tmp_path / "private").rglob("request.json"))
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()
