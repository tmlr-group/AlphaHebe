"""Real AlphaDiana Runner/scorer with a deterministic local model endpoint."""

import json
import os
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.artifacts import (
    ArtifactPayload,
    PromptCandidateProposal,
    PromptPatch,
    RolePromptTarget,
)
from alphahebe.artifacts.prompt.proposal import text_digest
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.diana.runtime.artifacts import (
    ConfigurationArtifactAdapter,
    DianaAgentConfigCodec,
)
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    DianaExecutor,
    EvaluationEnvelope,
)
from alphahebe.optimization.lifecycle import PromptOptimizationController
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.runs import RunRepository


@pytest.fixture
def model_endpoint():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if request["model"] == "judge-fail-fixture":
                self.send_response(502)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if request["model"] == "judge-fixture":
                answer = '{"correct": true, "rationale": "equivalent"}'
            elif "program-v2" in request["messages"][0]["content"]:
                answer = "```python\nscore = 2\n```"
            elif "program-v1" in request["messages"][0]["content"]:
                answer = "```python\nscore = 1\n```"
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


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _evox_checkout(tmp_path, *, failed_evaluation=False, candidate_error=None):
    root = tmp_path / "skydiscover-checkout"
    problem = root / "benchmarks" / "fixture"
    package = root / "skydiscover"
    evaluation = package / "evaluation"
    utils = package / "utils"
    problem.mkdir(parents=True)
    evaluation.mkdir(parents=True)
    utils.mkdir(parents=True)
    (problem / "initial_program.py").write_text("score = 0\n")
    (problem / "evaluator.py").write_text("PROTECTED = 'never-send-to-agent'\n")
    (package / "__init__.py").write_text("")
    (package / "config.py").write_text(
        "class EvaluatorConfig:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.__dict__.update(kwargs)\n"
    )
    (utils / "__init__.py").write_text("")
    (utils / "code_utils.py").write_text(
        "import re\n"
        "def parse_full_rewrite(llm_response, language='python'):\n"
        "    matches = re.findall(r'```' + language + r'\\n(.*?)```', llm_response, re.DOTALL)\n"
        "    if matches:\n"
        "        return matches[0].strip()\n"
        "    matches = re.findall(r'```(.*?)```', llm_response, re.DOTALL)\n"
        "    return matches[0].strip() if matches else llm_response\n"
    )
    (evaluation / "__init__.py").write_text(
        "class Result:\n"
        "    def __init__(self, score):\n"
        "        self.metrics = {'combined_score': score}\n"
        f"        if {failed_evaluation!r}: self.metrics = {{'error': 0.0, 'timeout': True}}\n"
        f"        if {candidate_error is not None!r}: "
        f"self.metrics = {{'combined_score': 0.0, 'error': {candidate_error!r}}}\n"
        "        self.artifacts = {'status': 'success'}\n"
        "class Evaluator:\n"
        "    async def evaluate_program(self, source, program_id, mode='train'):\n"
        "        assert program_id == 'fixture'\n"
        "        assert mode == 'train'\n"
        "        return Result(2.0 if source == 'score = 2' else 1.0)\n"
        "    def close(self):\n"
        "        pass\n"
        "def create_evaluator(config, max_concurrent=1):\n"
        "    return Evaluator()\n"
    )
    _git(root, "init")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _git(root, "config", "user.name", "Fixture")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture")
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    return root, revision


def _evox_envelope(root, revision):
    return EvaluationEnvelope(
        {
            "benchmark_name": "evox_problems",
            "scorer_name": "evox_problems",
            "benchmark_config": {
                "repository_path": str(root),
                "revision": revision,
                "problems": [{"path": "benchmarks/fixture"}],
            },
            "task_retries": 0,
            "num_samples": 1,
        },
        imports=("alphadiana.benchmarks.skydiscover.problems",),
    )


def test_evox_generated_program_crosses_private_worker(tmp_path, model_endpoint):
    endpoint, requests = model_endpoint
    root, revision = _evox_checkout(tmp_path)
    executor = DianaExecutor(tmp_path / "private", _evox_envelope(root, revision))

    baseline = executor.execute(
        DianaAgentConfigCodec().dump(material(endpoint, "program-v1")),
        candidate_id="baseline",
    )
    improved = executor.execute(
        DianaAgentConfigCodec().dump(material(endpoint, "program-v2")),
        candidate_id="improved",
    )

    assert baseline.status == "complete" and baseline.score == 1.0
    assert improved.status == "complete" and improved.score == 2.0
    assert len(requests) == 2
    assert all("never-send-to-agent" not in json.dumps(request) for request in requests)


def test_evox_unsuccessful_evaluation_never_crosses_worker_as_reward(tmp_path, model_endpoint):
    endpoint, requests = model_endpoint
    root, revision = _evox_checkout(tmp_path, failed_evaluation=True)
    executor = DianaExecutor(tmp_path / "private", _evox_envelope(root, revision))
    result = executor.execute(
        DianaAgentConfigCodec().dump(material(endpoint, "program-v1")),
        candidate_id="invalid-evaluation",
    )
    assert len(requests) == 1
    assert result.status == "failed"
    assert result.score is None


@pytest.mark.parametrize("candidate_error", ["Timeout", "Invalid shapes", "invalid syntax"])
def test_evox_candidate_verdict_crosses_worker_as_low_score(
    tmp_path, model_endpoint, candidate_error
):
    endpoint, requests = model_endpoint
    root, revision = _evox_checkout(tmp_path, candidate_error=candidate_error)
    executor = DianaExecutor(tmp_path / "private", _evox_envelope(root, revision))
    result = executor.execute(
        DianaAgentConfigCodec().dump(material(endpoint, "program-v1")),
        candidate_id="candidate-failure",
    )
    assert len(requests) == 1
    assert result.status == "complete"
    assert result.score == 0.0


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="RunRepository requires POSIX directory fsync",
)
def test_evox_generated_program_flows_through_hebe_optimization(
    tmp_path,
    model_endpoint,
):
    endpoint, requests = model_endpoint
    root, revision = _evox_checkout(tmp_path)
    evaluation = _evox_envelope(root, revision)
    repository = RunRepository(tmp_path / "history")
    repository.create_run("evox", {"kind": "end-to-end-program-fixture"})
    slot = ConfigSelector(("config", "system_prompt"))
    adapter = ConfigurationArtifactAdapter(
        repository,
        "evox",
        policy=StructuredMutationPolicy(frozenset({slot})),
        prompt_slots={"solver": slot},
    )
    baseline = adapter.seed(material(endpoint, "program-v1"))
    executor = DianaExecutor(tmp_path / "private", evaluation)
    collector = RepositoryEvidenceCollector(
        DianaEvidenceCollector(repository, executor),
        repository,
        run_id="evox",
        authority="promotion",
        envelope=executor.identity,
    )

    class Method:
        target = RolePromptTarget("solver")

        def propose(self, incumbent):
            return PromptCandidateProposal(
                PromptPatch(
                    self.target,
                    text_digest(incumbent),
                    "program-v2",
                    "program-improvement-fixture",
                )
            )

    result = PromptOptimizationController(
        Method(),
        adapter,
        promotion_collector=collector,
        repository=repository,
        run_id="evox",
    ).run(baseline)

    assert result.promoted, result.to_record()
    assert result.incumbent.score == 1.0
    assert result.candidate.score == 2.0
    assert result.incumbent.successes == (True,)
    assert result.candidate.successes == (True,)
    assert len(requests) == 2
    assert all("never-send-to-agent" not in json.dumps(request) for request in requests)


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
    from dataclasses import asdict

    from alphahebe.integrations.diana.runtime import execution as execution_module
    from alphahebe.optimization.evidence import ExecutionEvidence

    endpoint, requests = model_endpoint
    config = material(endpoint, "Perform addition")
    payload = DianaAgentConfigCodec().dump(config)
    executor = DianaExecutor(tmp_path / "capture", envelope())
    identity = json.loads(json.dumps(executor.identity))
    timeouts = []
    original_run = execution_module.run_process_group

    def observe_run(args, **kwargs):
        timeouts.append(kwargs["timeout"])
        assert kwargs["terminate_grace"] == 0
        return original_run(args, **kwargs)

    monkeypatch.setattr(execution_module, "run_process_group", observe_run)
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


@pytest.mark.parametrize(
    "envelope_timeout,requested_timeout,expected_limit",
    [(None, None, None), (None, 60.0, 60.0), (60.0, None, 60.0), (120.0, 60.0, 60.0)],
)
def test_optional_deadline_reaches_actual_worker(
    tmp_path, model_endpoint, monkeypatch, envelope_timeout, requested_timeout, expected_limit
):
    from dataclasses import replace

    from alphahebe.integrations.diana.runtime import execution as execution_module

    endpoint, calls = model_endpoint
    executor = DianaExecutor(
        tmp_path / "optional-timeout", replace(envelope(), timeout_seconds=envelope_timeout)
    )
    observed = []
    original_run = execution_module.run_process_group

    def run(args, **kwargs):
        observed.append(kwargs["timeout"])
        return original_run(args, **kwargs)

    monkeypatch.setattr(execution_module, "run_process_group", run)
    evidence = executor.execute(
        DianaAgentConfigCodec().dump(material(endpoint, "Perform addition")),
        candidate_id="optional-timeout",
        timeout_s=requested_timeout,
    )
    assert evidence.status == "complete", evidence.error
    assert len(calls) == len(observed) == 1
    metadata = json.loads(next(executor.root.glob("*/execution.json")).read_text())
    if expected_limit is None:
        assert observed == [None]
        assert metadata["worker_timeout_seconds"] is None
    else:
        assert 0 < observed[0] <= expected_limit
        assert metadata["worker_timeout_seconds"] == observed[0]


@pytest.mark.parametrize("invalid", [True, False, 0, -1, float("inf"), float("nan"), "none"])
def test_optional_evaluation_timeout_rejects_invalid_values(invalid):
    from dataclasses import replace

    with pytest.raises(ValueError, match="Evaluation timeout"):
        replace(envelope(), timeout_seconds=invalid)


@pytest.mark.parametrize("trial_timeout,envelope_timeout", [(60.0, 120.0), (120.0, 60.0)])
def test_search_deadline_reaches_live_worker_and_terminal_failure_resumes_without_call(
    tmp_path, monkeypatch, trial_timeout, envelope_timeout
):
    """Force timeout only after the real Diana worker reaches a blocked model call."""
    import subprocess
    from dataclasses import replace
    from types import SimpleNamespace

    import alphahebe._internal.deadline as deadlines
    from alphahebe.integrations.diana.runtime import execution as execution_module
    from alphahebe.optimization.lifecycle.contracts import TrialBudget
    from alphahebe.optimization.lifecycle.controller import _MeteredSearchTrials
    from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
    from alphahebe.runs.search_journal import SearchJournal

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
    original_run = execution_module.run_process_group
    workers = []

    def expire_after_model_call(args, **kwargs):
        timeout = kwargs["timeout"]
        assert 0 < timeout <= min(trial_timeout - 7.0, envelope_timeout)
        original_record = kwargs["on_spawn"]

        def expire(pid):
            workers.append(pid)
            original_record(pid)
            assert arrived.wait(45), "Real worker never reached the model endpoint"
            raise subprocess.TimeoutExpired(args, timeout)

        return original_run(args, **{**kwargs, "on_spawn": expire})

    monkeypatch.setattr(execution_module, "run_process_group", expire_after_model_call)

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
        assert len(workers) == 1
        with pytest.raises(ProcessLookupError):
            os.kill(workers[0], 0)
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
        imports=("alphadiana.benchmarks.hle.verified",),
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


def test_exhausted_hle_judge_failure_invalidates_private_evidence(
    tmp_path,
    model_endpoint,
    monkeypatch,
):
    endpoint, requests = model_endpoint
    monkeypatch.setenv("HLE_JUDGE_KEY", "private-judge-key")
    evaluation = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "hle_verified",
            "benchmark_config": {
                "problems": [
                    {
                        "id": "judge-unavailable",
                        "problem": "Express one half as a percentage.",
                        "answer": "0.5",
                    }
                ]
            },
            "scorer_config": {
                "api_base": endpoint,
                "judge_model": "judge-fail-fixture",
            },
            "task_retries": 0,
        },
        imports=("alphadiana.benchmarks.hle.verified",),
        scorer_credential_env={"api_key": "HLE_JUDGE_KEY"},
    )
    executor = DianaExecutor(tmp_path / "private", evaluation)

    result = executor.execute(
        DianaAgentConfigCodec().dump(material(endpoint, "Return equivalent")),
        candidate_id="candidate",
    )

    assert result.status == "failed"
    assert result.score is None
    assert len(requests) == 4
    task_records = [
        json.loads(path.read_text())
        for path in (tmp_path / "private").rglob("judge-unavailable.json")
    ]
    assert len(task_records) == 1
    assert len(task_records[0]) == 1
    record = task_records[0][0]
    assert record["correct"] is None and record["score"] is None
    assert record["error"]["error_type"] == "hle_judge_unavailable"
    assert record["metadata"]["hle_judge"]["valid_evaluation"] is False
    assert "502" in record["metadata"]["hle_judge"]["error"]


def _stub_worker_interpreter(path, *, commit=None, code_digest=None, python="9.9.stub"):
    """An executable answering the identity probe like a foreign worker env.

    Defaults keep the invoking package's Diana pin and Hebe implementation
    contract while differing in Python version - the legitimate
    cross-environment case; override ``commit``/``code_digest`` to simulate
    a stale worker installation.
    """
    import json as _json

    from alphahebe.integrations.diana.runtime.provenance import (
        implementation_identity,
        verify_runtime,
    )

    expected = implementation_identity()
    report = _json.dumps(
        {
            "runtime": {
                **verify_runtime(),
                "commit": commit if commit is not None else verify_runtime()["commit"],
            },
            "implementation": {
                "package": expected["package"],
                "version": expected["version"],
                "code_digest": code_digest if code_digest is not None else expected["code_digest"],
                "core": expected["core"],
                "python": python,
                "dependencies": {},
            },
            "plugin_code": {},
        }
    )
    path.write_text(f"#!/bin/sh\nprintf '%s' {_json.dumps(report)}\n")
    path.chmod(0o755)
    return path


def test_executor_launch_binds_the_configured_runtime(tmp_path, monkeypatch):
    """Protected evaluation launches the configured interpreter and GPU scope.

    With the parent confined to GPU 7 and the executor configured for GPU 3,
    the worker command must use the bound interpreter, GPU 3 and the
    configured library path — never the parent runtime or inherited device.
    """
    import alphahebe.integrations.diana.runtime.execution as execution_module
    from alphahebe.artifacts import ArtifactPayload

    interpreter = _stub_worker_interpreter(tmp_path / "venv-python")
    executor = DianaExecutor(
        tmp_path / "bound", envelope(), python=interpreter, gpu="3", library_path="/opt/model-libs"
    )
    assert executor.identity["launch"] == {
        "python": str(interpreter),
        "gpu": "3",
        "library_path": "/opt/model-libs",
    }
    assert executor.identity["implementation"]["python"] == "9.9.stub"
    assert executor.identity["runtime"] == executor.runtime

    captured = {}

    def fake_popen(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["env"] = dict(kwargs["env"])
        captured["request"] = json.loads(Path(argv[3]).read_text())
        raise RuntimeError("launch-probe")

    monkeypatch.setattr(execution_module.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    payload = ArtifactPayload(
        b"probe",
        artifact_kind="agent-config",
        provider="test",
        media_type="application/json",
        schema_version="1",
        codec="diana",
        codec_version="1",
    )
    evidence, result = executor._run_material(
        payload, {"name": "probe-agent", "config": {}}, candidate_id="probe"
    )
    assert evidence.status == "failed"
    assert result is None
    assert captured["argv"][:3] == [
        str(interpreter),
        "-m",
        "alphahebe.integrations.diana.runtime.worker",
    ]
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "3"
    assert captured["env"]["LD_LIBRARY_PATH"] == "/opt/model-libs"
    # The request the worker validates itself against carries the identity the
    # configured (stub) environment reported, not the parent's.
    assert captured["request"]["implementation"]["python"] == "9.9.stub"
    assert captured["request"]["plugin_code"] == {}


def test_pi_ale_workspace_dispatch_carries_both_frozen_fields(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.runtime import execution as execution_module
    from alphahebe.integrations.diana.runtime import native

    material = {
        "name": "pi",
        "version": "fixture",
        "config": {"workspace_output_file": "solution.cpp"},
    }
    payload = ArtifactPayload(
        b"probe", "agent-config", "test", "application/json", "1", "diana", "1"
    )
    configuration = {
        "benchmark_name": "ale_bench",
        "scorer_name": "ale_bench",
        "scorer_config": {"evaluation_mode": "public", "submission_source": "workspace"},
    }
    captured = []

    def fake_worker(argv, **kwargs):
        request = json.loads(Path(argv[3]).read_text())
        captured.append(request)
        result = {
            "runtime": request["runtime"],
            "summary": {"failed": 0, "completed": 1, "mean_score": 4.0, "total_tokens": {}},
            "records": [{"task_id": "ahc008", "score": 4.0, "correct": True}],
            "dataset_digest": "f" * 64,
            "manifest": {
                "expected_task_ids": ["ahc008"],
                "expected_sample_count": 1,
                "num_samples": 1,
            },
        }
        Path(argv[4]).write_text(json.dumps(result))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(execution_module, "run_process_group", fake_worker)
    monkeypatch.setattr(
        native, "native_harness", lambda: SimpleNamespace(cleanup_podman_execution=lambda _: None)
    )

    for index, scorer_config in enumerate(
        ({"evaluation_mode": "public"}, {"submission_source": "response"})
    ):
        executor = DianaExecutor(
            tmp_path / f"rejected-{index}",
            EvaluationEnvelope({**configuration, "scorer_config": scorer_config}),
        )
        with pytest.raises(ValueError, match="scorer_config.submission_source: workspace"):
            executor._run_material(payload, material, candidate_id="bad")
        assert not any(executor.root.iterdir())
    assert not captured

    executor = DianaExecutor(tmp_path / "verified", EvaluationEnvelope(configuration))
    with pytest.raises(ValueError, match="requires workspace_output_file: solution.cpp"):
        executor._run_material(payload, {**material, "config": {}}, candidate_id="bad")
    assert not captured
    evidence, _ = executor._run_material(payload, material, candidate_id="candidate")
    assert evidence.status == "complete"
    assert captured[0]["agent"]["config"]["workspace_output_file"] == "solution.cpp"
    assert captured[0]["evaluation"]["scorer_config"] == configuration["scorer_config"]


@pytest.mark.parametrize("supports_workspace", [False, True])
def test_pi_ale_worker_checks_runtime_before_constructing_runner(
    tmp_path, monkeypatch, supports_workspace
):
    from alphadiana.benchmarks.ale.ale_bench import ALEBenchScorer
    from alphadiana.workflows import runner

    from alphahebe.integrations.diana.runtime import native, worker

    calls = []

    class RunnerConstructed(Exception):
        pass

    def record_runner(config):
        calls.append(config)
        raise RunnerConstructed

    monkeypatch.setattr(runner, "Runner", record_runner)
    monkeypatch.setattr(native, "validate_target_config", lambda agent: calls.append(agent))
    if supports_workspace:
        monkeypatch.setattr(ALEBenchScorer, "score_source", lambda *_: None, raising=False)
    else:
        monkeypatch.delattr(ALEBenchScorer, "score_source", raising=False)
    request = {
        "agent": {
            "name": "pi",
            "version": "fixture",
            "config": {"workspace_output_file": "solution.cpp"},
        },
        "evaluation": {
            "benchmark_name": "ale_bench",
            "scorer_name": "ale_bench",
            "scorer_config": {"evaluation_mode": "public", "submission_source": "workspace"},
        },
        "implementation": worker.implementation_identity(),
        "plugin_code": {},
        "runtime": worker.verify_runtime(),
        "output_dir": str(tmp_path),
        "execution_id": "a" * 32,
    }
    if supports_workspace:
        with pytest.raises(RunnerConstructed):
            worker.run_request(request)
        validated, config = calls
        assert validated["config"]["workspace_output_file"] == "solution.cpp"
        assert config.scorer_config["submission_source"] == "workspace"
    else:
        with pytest.raises(RuntimeError, match="Diana PR #327"):
            worker.run_request(request)
        assert calls == []


def test_executor_launch_defaults_keep_parent_confinement(tmp_path, monkeypatch):
    """Without a configured runtime the parent interpreter and GPU stay."""
    import alphahebe.integrations.diana.runtime.execution as execution_module
    from alphahebe.artifacts import ArtifactPayload

    executor = DianaExecutor(tmp_path / "default", envelope())
    assert executor.python is None and executor.gpu is None
    captured = {}

    def fake_popen(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["env"] = dict(kwargs["env"])
        request = Path(argv[-2])
        captured["request_mode"] = stat.S_IMODE(request.stat().st_mode)
        raise RuntimeError("launch-probe")

    monkeypatch.setattr(execution_module.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    payload = ArtifactPayload(
        b"probe",
        artifact_kind="agent-config",
        provider="test",
        media_type="application/json",
        schema_version="1",
        codec="diana",
        codec_version="1",
    )
    evidence, _ = executor._run_material(
        payload, {"name": "probe-agent", "config": {}}, candidate_id="probe"
    )
    assert evidence.status == "failed"
    assert captured["argv"][0] == sys.executable
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "5"
    assert "LD_LIBRARY_PATH" not in captured["env"]
    assert captured["request_mode"] == 0o600
    assert not list(executor.root.rglob("request.json"))


@pytest.mark.parametrize("field", ["credential_env", "scorer_credential_env"])
def test_executor_missing_credential_leaves_no_execution(tmp_path, monkeypatch, field):
    name = "ALPHAHEBE_TEST_REQUIRED_CREDENTIAL"
    monkeypatch.delenv(name, raising=False)
    executor = DianaExecutor(
        tmp_path / "private",
        EvaluationEnvelope(dict(envelope().configuration), **{field: {"api_key": name}}),
    )
    payload = DianaAgentConfigCodec().dump(material("http://127.0.0.1:1/v1"))
    with pytest.raises(ValueError, match=name):
        executor.execute(payload, candidate_id="missing-credential")
    assert list(executor.root.iterdir()) == []


def test_executor_rejects_invalid_runtime_selection(tmp_path):
    with pytest.raises(ValueError, match="installed executable"):
        DianaExecutor(tmp_path / "missing-python", envelope(), python=tmp_path / "absent")
    with pytest.raises(ValueError, match="physical GPU indices"):
        DianaExecutor(tmp_path / "bad-gpu", envelope(), gpu="all")
    with pytest.raises(ValueError, match="physical GPU indices"):
        DianaExecutor(tmp_path / "dup-gpu", envelope(), gpu="3,3")


@pytest.mark.parametrize("proxy_key", ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"])
def test_executor_proxy_forward_keeps_loopback_direct(monkeypatch, tmp_path, proxy_key):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(proxy_key, "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "offline.example,127.0.0.1")
    monkeypatch.delenv("no_proxy", raising=False)
    executor = DianaExecutor(tmp_path / "x", envelope(), python=None, gpu="5")
    env = executor._launch_environment()
    assert env[proxy_key] == "http://proxy.example:3128"
    assert env["NO_PROXY"].split(",") == ["offline.example", "127.0.0.1", "localhost", "::1"]
    assert env["no_proxy"] == env["NO_PROXY"]


def test_hle_dataset_token_reaches_only_hle_execution_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "private-dataset-token")
    hle = DianaExecutor(
        tmp_path / "hle",
        EvaluationEnvelope({"benchmark_name": "hle_verified", "scorer_name": "hle_verified"}),
    )
    assert "HF_TOKEN" not in hle._launch_environment()
    assert hle._launch_environment(for_execution=True)["HF_TOKEN"] == "private-dataset-token"
    other = DianaExecutor(tmp_path / "other", envelope())
    assert "HF_TOKEN" not in other._launch_environment(for_execution=True)


def test_public_hf_cache_and_mirror_reach_worker_without_token(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_TOKEN", "private-dataset-token")
    executor = DianaExecutor(
        tmp_path / "swe",
        EvaluationEnvelope(
            {"benchmark_name": "swe_bench", "scorer_name": "swe_bench"},
            provenance_mode="source_snapshot",
        ),
    )
    env = executor._launch_environment(for_execution=True)
    assert env["HF_HOME"] == str(tmp_path / "hf")
    assert env["HF_ENDPOINT"] == "https://hf-mirror.example"
    assert env["HF_DATASETS_CACHE"] == str(tmp_path / "datasets")
    assert env["HF_HUB_CACHE"] == str(tmp_path / "hub")
    assert "HF_TOKEN" not in env


def test_container_registry_override_reaches_execution_worker(monkeypatch, tmp_path):
    registry_config = tmp_path / "registries.conf"
    monkeypatch.setenv("CONTAINERS_REGISTRIES_CONF", str(registry_config))
    from alphahebe.integrations.diana.runtime.execution import _WORKER_ENV_KEYS

    assert "CONTAINERS_REGISTRIES_CONF" in _WORKER_ENV_KEYS


@pytest.mark.parametrize("benchmark", ["ale_bench", "unused"])
@pytest.mark.parametrize("for_execution", [False, True])
def test_official_ale_worker_receives_only_its_selected_runtime_paths(
    tmp_path, monkeypatch, benchmark, for_execution
):
    selected = {
        "DOCKER_HOST": "unix:///tmp/owned-ale.sock",
        "ALE_BENCH_DATA": str(tmp_path / "data"),
        "ALE_BENCH_CACHE": str(tmp_path / "cache"),
    }
    for name, value in selected.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("UNRELATED_API_KEY", "private-fixture-value")
    executor = DianaExecutor(
        tmp_path / "worker",
        EvaluationEnvelope({"benchmark_name": benchmark, "scorer_name": "exact_match"}),
    )
    env = executor._launch_environment(for_execution=for_execution)
    for name, value in selected.items():
        if for_execution and benchmark == "ale_bench":
            assert env[name] == value
        else:
            assert name not in env
    assert "UNRELATED_API_KEY" not in env


def test_executor_identity_comes_from_the_configured_environment(tmp_path):
    """A configured interpreter's own report is the frozen identity, so the
    worker handshake matches across distinct parent/worker environments."""
    from alphahebe.integrations.diana.runtime.provenance import (
        implementation_identity,
        verify_runtime,
    )

    interpreter = _stub_worker_interpreter(tmp_path / "venv-python")
    executor = DianaExecutor(tmp_path / "cross-env", envelope(), python=interpreter)
    assert executor.identity["implementation"]["python"] == "9.9.stub"
    assert executor.identity["implementation"]["python"] != implementation_identity()["python"]
    assert executor.identity["plugin_code"] == {}
    assert executor.runtime["package"] == "alphadiana"
    assert executor.runtime["commit"] == verify_runtime()["commit"]


def test_executor_preflight_rejects_a_broken_configured_interpreter(tmp_path):
    broken = tmp_path / "broken-python"
    broken.write_text("#!/bin/sh\necho 'traceback of doom' >&2\nexit 3\n")
    broken.chmod(0o755)
    with pytest.raises(ValueError, match="traceback of doom"):
        DianaExecutor(tmp_path / "broken", envelope(), python=broken)

    garbage = tmp_path / "garbage-python"
    garbage.write_text("#!/bin/sh\nprintf 'not-json'\n")
    garbage.chmod(0o755)
    with pytest.raises(ValueError, match="unusable worker identity"):
        DianaExecutor(tmp_path / "garbage", envelope(), python=garbage)


def test_worker_still_rejects_a_stale_recorded_identity():
    """The provenance check itself must stay strict across environments."""
    from alphahebe.integrations.diana.runtime import worker
    from alphahebe.integrations.diana.runtime.provenance import (
        implementation_identity,
        plugin_identity,
    )

    request = {
        "implementation": {**implementation_identity(), "python": "0.0.0-foreign"},
        "plugin_code": plugin_identity(()),
        "imports": [],
    }
    with pytest.raises(RuntimeError, match="identity was recorded"):
        worker.run_request(request)


def test_executor_rejects_a_stale_worker_installation(tmp_path):
    """A foreign Diana pin or Hebe build in the configured environment is a
    preflight failure even though the child validates against itself."""
    stale_pin = _stub_worker_interpreter(tmp_path / "stale-pin", commit="a3fb5a11" + "0" * 32)
    with pytest.raises(ValueError, match="approved Diana package pin"):
        DianaExecutor(tmp_path / "stale-pin-out", envelope(), python=stale_pin)

    stale_hebe = _stub_worker_interpreter(tmp_path / "stale-hebe", code_digest="f" * 64)
    with pytest.raises(ValueError, match="different Hebe implementation"):
        DianaExecutor(tmp_path / "stale-hebe-out", envelope(), python=stale_hebe)


def test_executor_probes_from_the_neutral_executor_root(tmp_path, monkeypatch):
    """The probe must resolve imports from the executor's private root, not
    the caller's working directory (which can shadow an installed package
    with a source checkout)."""
    import subprocess as subprocess_module

    import alphahebe.integrations.diana.runtime.execution as execution_module
    from alphahebe.integrations.diana.runtime.provenance import (
        implementation_identity,
        verify_runtime,
    )

    captured = {}
    real_run = execution_module.subprocess.run

    def fake_run(argv, **kwargs):
        if "-c" not in argv or "implementation_identity" not in str(argv[argv.index("-c") + 1]):
            return real_run(argv, **kwargs)
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = dict(kwargs["env"])
        report = json.dumps(
            {
                "runtime": verify_runtime(),
                "implementation": implementation_identity(),
                "plugin_code": {},
            }
        )
        return subprocess_module.CompletedProcess(argv, 0, stdout=report, stderr="")

    monkeypatch.setattr(execution_module.subprocess, "run", fake_run)
    interpreter = tmp_path / "venv-python"
    interpreter.write_text("#!/bin/sh\ntrue\n")
    interpreter.chmod(0o755)
    executor = DianaExecutor(tmp_path / "neutral", envelope(), python=interpreter)
    assert captured["cwd"] == executor.root
    assert captured["cwd"] != Path.cwd()
    assert captured["env"]["PATH"]


def test_executor_probe_executes_under_a_real_interpreter(tmp_path):
    """The probe program itself must run: a syntax or import mistake in
    _IDENTITY_PROBE would otherwise ship green behind echo-stub tests."""
    import sys as _sys

    from alphahebe.integrations.diana.runtime.provenance import (
        implementation_identity,
        verify_runtime,
    )

    executor = DianaExecutor(tmp_path / "real-probe", envelope(), python=_sys.executable)
    assert executor.identity["implementation"] == implementation_identity()
    assert executor.identity["runtime"] == verify_runtime()


def test_executor_preflight_cleans_up_a_freshly_created_root(tmp_path):
    stale = _stub_worker_interpreter(tmp_path / "stale", commit="dead" * 10)
    root = tmp_path / "fresh-root"
    with pytest.raises(ValueError, match="approved Diana package pin"):
        DianaExecutor(root, envelope(), python=stale)
    assert not root.exists()
