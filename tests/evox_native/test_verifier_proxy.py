"""Synthetic trusted-verifier transport checks, not benchmark quality claims."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.benchmarks._evox_native_codec import Codec
from alphahebe.integrations.diana.benchmarks.evox_native import (
    EvoXNativeScorer,
    _correctness,
    _evaluate_original,
    _verdict_excerpt,
)
from alphahebe.integrations.diana.benchmarks.evox_problems import EvoXEvaluationError


def test_native_benchmark_accepts_deeply_immutable_evaluation_configuration(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.benchmarks import evox_native
    from alphahebe.integrations.diana.execution import EvaluationEnvelope

    seed = tmp_path / "seed.py"
    seed.write_text("def solve(): return 7\n")
    evaluator = tmp_path / "evaluator" / "evaluator.py"
    evaluator.parent.mkdir()
    evaluator.write_text("# constructed verifier fixture\n")
    monkeypatch.setattr(evox_native, "_verify_checkout", lambda *args: (tmp_path, "a" * 40))
    task = {
        "id": "fixture",
        "source_repository": str(tmp_path),
        "source_revision": "a" * 40,
        "seed_file": str(seed),
        "seed_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
        "evaluator_file": str(evaluator),
        "evaluator_sha256": hashlib.sha256(evaluator.read_bytes()).hexdigest(),
        "evaluator_tree_sha256": evox_native._tree_digest(evaluator.parent),
        "public_prompt": "Solve the constructed fixture.",
        "public_prompt_sha256": hashlib.sha256(b"Solve the constructed fixture.").hexdigest(),
    }
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "evox_native",
            "scorer_name": "evox_native",
            "benchmark_config": {"task": task, "authority": "search"},
        }
    )
    loaded = evox_native.EvoXNativeBenchmark().load_tasks(
        envelope.configuration["benchmark_config"]
    )
    assert loaded[0].task_id == "evox_fixture"
    assert "def solve(): return 7" in loaded[0].problem


class Session:
    def __init__(self):
        self.requests = []

    def call(self, request, **kwargs):
        self.requests.append(request)
        return SimpleNamespace(value=Codec().encode(7), candidate_error=None)


def test_scorer_binds_private_process_registry_to_worker_directory(tmp_path, monkeypatch):
    from alphahebe.integrations.diana import native_program

    monkeypatch.chdir(tmp_path)
    captured = {}

    def runner(config, *, control_root):
        captured.update(config=config, control_root=control_root)
        return SimpleNamespace(identity={"runtime": "fixture-independent-of-registry-path"})

    monkeypatch.setattr(native_program, "NativePythonRunner", runner)
    scorer = EvoXNativeScorer()
    public_runtime = {"runtime": "fixture-independent-of-registry-path"}
    scorer.setup({"native": {"python": sys.executable}, "runtime_identity": public_runtime})
    assert captured["control_root"] == tmp_path / "native-processes"
    assert not hasattr(captured["config"], "control_root")
    assert scorer.runtime_identity == public_runtime
    assert str(tmp_path) not in json.dumps(scorer.runtime_identity)


@pytest.mark.parametrize(
    "source,expected_correct",
    [
        (" \nTOKEN = '```python'\ndef solve():\n    return 7\n\n", True),
        ("```python\ndef solve():\n    return 7\n```\n", False),
    ],
)
def test_scorer_transports_exact_raw_source_and_keeps_invalid_source_attributable(
    tmp_path, monkeypatch, source, expected_correct
):
    # AST parsing models initialization attribution only; no generated Python
    # executes in this test or in the trusted verifier process.
    from alphahebe.integrations.diana.benchmarks import evox_native as module

    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import importlib.util\n"
        "def evaluate(program_path):\n"
        "    try:\n"
        "        spec=importlib.util.spec_from_file_location('program',program_path)\n"
        "        program=importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(program)\n"
        "        return {'combined_score': program.solve() / 7, 'validity': 1}\n"
        "    except Exception as exc:\n"
        "        return {'combined_score': 0, 'validity': 0, 'error': str(exc)}\n"
    )
    bound = {
        "id": "synthetic_transport_fixture",
        "authority": "search",
        "evaluator_file": str(evaluator),
        "evaluator_env": {},
        "helper_files": {},
        "evaluator_sha256": "a" * 64,
        "evaluator_tree_sha256": "b" * 64,
        "source_revision": "c" * 40,
    }
    monkeypatch.setattr(module, "validate_native_task", lambda spec, authority: bound)
    received = []

    class SyntheticSession(Session):
        def __init__(self, text):
            super().__init__()
            self.initialization_error = None
            try:
                ast.parse(text)
            except SyntaxError:
                self.initialization_error = json.dumps({"exception_type": "SyntaxError"})

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def start(text, **kwargs):
        received.append(text)
        return SyntheticSession(text)

    scorer = EvoXNativeScorer()
    scorer.runtime_identity = {"synthetic": True}
    scorer.runner = SimpleNamespace(preflight=lambda: scorer.runtime_identity, start=start)
    result = scorer.score(
        SimpleNamespace(
            metadata={"native_task": {"authority": "search"}}, ground_truth="protected"
        ),
        SimpleNamespace(answer=source, metadata={}),
    )
    assert received == [source]
    assert result.metadata["source_sha256"] == hashlib.sha256(source.encode()).hexdigest()
    assert result.correct is expected_correct
    assert result.score == (1.0 if expected_correct else 0.0)
    if not expected_correct:
        assert result.metadata["candidate_error"] == "SyntaxError: candidate execution failed"
        assert result.metadata["candidate_calls"] == 0


@pytest.mark.parametrize("source", [None, 7, "", " \n"])
def test_missing_or_nontext_source_remains_fatal(source):
    scorer = EvoXNativeScorer()
    with pytest.raises(EvoXEvaluationError) as error:
        scorer.score(SimpleNamespace(), SimpleNamespace(answer=source, metadata={}))
    assert error.value.stage == "source"


@pytest.mark.parametrize(
    "import_statement",
    [
        "spec = importlib.util.spec_from_file_location('program', program_path)\n"
        "    program = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(program)",
        "program = __import__(os.path.basename(program_path)[:-3])",
    ],
)
def test_only_exact_candidate_import_is_proxied(tmp_path, import_statement):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import importlib.util, os\n"
        "def evaluate(program_path):\n    " + import_statement + "\n"
        "    result = program.solve()\n"
        "    assert result == 7\n"
        "    return {'combined_score': result / 7}\n"
    )
    session = Session()
    metrics, _, proxy = _evaluate_original(
        {"evaluator_file": str(evaluator), "evaluator_env": {}}, session
    )
    assert metrics["combined_score"] == 1
    assert proxy.calls == 1
    assert session.requests[0]["function"] == "solve"


def test_transport_failure_cannot_be_swallowed_into_measured_zero(tmp_path):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import importlib.util\n"
        "def evaluate(program_path):\n"
        "    try:\n"
        "        spec=importlib.util.spec_from_file_location('program',program_path)\n"
        "        program=importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(program)\n"
        "        program.solve()\n"
        "    except Exception:\n"
        "        return {'combined_score': 0}\n"
    )

    class BrokenSession:
        def call(self, request, **kwargs):
            raise OSError("RPC failed")

    with pytest.raises(RuntimeError, match="RPC transport failed"):
        _evaluate_original({"evaluator_file": str(evaluator), "evaluator_env": {}}, BrokenSession())


def test_non_wireerror_decode_failure_cannot_be_swallowed_into_score_zero(tmp_path):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import importlib.util\n"
        "def evaluate(program_path):\n"
        "    try:\n"
        "        spec=importlib.util.spec_from_file_location('program',program_path)\n"
        "        program=importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(program)\n"
        "        program.solve()\n"
        "    except Exception:\n"
        "        return {'combined_score': 0}\n"
    )

    class MalformedSession:
        def call(self, request, **kwargs):
            return SimpleNamespace(
                value={"kind": "ndarray", "dtype": [], "data": []}, candidate_error=None
            )

    with pytest.raises(RuntimeError, match="RPC transport failed"):
        _evaluate_original(
            {"evaluator_file": str(evaluator), "evaluator_env": {}}, MalformedSession()
        )


def test_unsupported_trusted_input_is_machinery_not_candidate_zero(tmp_path):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import importlib.util\n"
        "def evaluate(program_path):\n"
        "    try:\n"
        "        spec=importlib.util.spec_from_file_location('program',program_path)\n"
        "        program=importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(program)\n"
        "        program.solve(object())\n"
        "    except Exception:\n"
        "        return {'combined_score': 0}\n"
    )
    with pytest.raises(RuntimeError, match="RPC transport failed"):
        _evaluate_original({"evaluator_file": str(evaluator), "evaluator_env": {}}, Session())


def test_candidate_exception_is_an_attributable_original_verdict(tmp_path):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import importlib.util\n"
        "def evaluate(program_path):\n"
        "    try:\n"
        "        spec=importlib.util.spec_from_file_location('program',program_path)\n"
        "        program=importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(program)\n"
        "        program.solve()\n"
        "    except Exception as exc:\n"
        "        return {'combined_score': 0, 'error': str(exc)}\n"
    )

    class InvalidCandidate:
        def call(self, request, **kwargs):
            return SimpleNamespace(value=None, candidate_error="ValueError: invalid construction")

    metrics, _, proxy = _evaluate_original(
        {"evaluator_file": str(evaluator), "evaluator_env": {}}, InvalidCandidate()
    )
    assert metrics["combined_score"] == 0
    assert "invalid construction" in metrics["error"]
    assert proxy.errors


@pytest.mark.parametrize("direct_import", [False, True])
def test_candidate_initialization_error_reaches_original_import_guard(tmp_path, direct_import):
    evaluator = tmp_path / "evaluator.py"
    importing = (
        "__import__(os.path.basename(program_path)[:-3])"
        if direct_import
        else "spec = importlib.util.spec_from_file_location('program', program_path)\n"
        "        module = importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(module)"
    )
    evaluator.write_text(
        "import importlib.util, os\n"
        "def evaluate(program_path):\n"
        "    try:\n        " + importing + "\n"
        "    except Exception as exc:\n"
        "        return {'combined_score': 0, 'error': str(exc)}\n"
        "    raise AssertionError('failed candidate import was accepted')\n"
    )
    session = SimpleNamespace(initialization_error="SyntaxError: candidate syntax")
    metrics, _, proxy = _evaluate_original(
        {"evaluator_file": str(evaluator), "evaluator_env": {}}, session
    )
    assert metrics["combined_score"] == 0
    assert "SyntaxError" in metrics["error"]
    assert proxy.calls == 0
    assert proxy.errors


def test_legacy_pickle_transport_is_not_called(tmp_path):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "def run_with_timeout(program_path,timeout_seconds=20):\n"
        "    raise AssertionError('pickle transport must not execute')\n"
        "def evaluate(program_path):\n"
        "    return {'combined_score': run_with_timeout(program_path)}\n"
    )
    session = Session()
    metrics, _, _ = _evaluate_original(
        {"evaluator_file": str(evaluator), "evaluator_env": {}}, session
    )
    assert metrics["combined_score"] == 7
    assert session.requests[0]["function"] == "run_packing"


def test_official_callable_timeout_helper_is_not_replaced(tmp_path):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import importlib.util\n"
        "def run_with_timeout(func,args=(),kwargs=None,timeout_seconds=30):\n"
        "    return func(*args,**(kwargs or {}))\n"
        "def evaluate(program_path):\n"
        "    spec=importlib.util.spec_from_file_location('program',program_path)\n"
        "    program=importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(program)\n"
        "    return {'combined_score': run_with_timeout(program.solve,args=(1,))}\n"
    )
    session = Session()
    metrics, _, _ = _evaluate_original(
        {"evaluator_file": str(evaluator), "evaluator_env": {}}, session
    )
    assert metrics["combined_score"] == 7
    assert session.requests[0]["function"] == "solve"
    assert Codec().decode(session.requests[0]["args"]) == (1,)


def test_arc_final_loader_uses_only_original_support_and_proxy(tmp_path):
    support = tmp_path / "arc_support.py"
    support.write_text("def check(value):\n    return value == 7\n")
    evaluator = tmp_path / "post_discovery_eval.py"
    evaluator.write_text(
        "from evaluator import check\n"
        "def load_program_module():\n    raise AssertionError('must proxy')\n"
        "def evaluate():\n"
        "    return {'metrics': {'combined_score': float(check(load_program_module().solve()))}}\n"
    )
    task = {
        "evaluator_file": str(evaluator),
        "evaluator_env": {},
        "arc_support_evaluator_file": str(support),
        "arc_support_evaluator_sha256": hashlib.sha256(support.read_bytes()).hexdigest(),
    }
    metrics, _, _ = _evaluate_original(task, Session())
    assert metrics["combined_score"] == 1
    assert Path.cwd() != tmp_path


def test_feedback_excerpt_excludes_private_sandbox_paths():
    assert (
        _verdict_excerpt(
            "Candidate failed: Traceback (most recent call last):\n"
            '  File "/private/task/worker.py", line 1\n'
            "ModuleNotFoundError: No module named 'missing'"
        )
        == "ModuleNotFoundError: candidate execution failed"
    )
    assert _verdict_excerpt("File not found: /private/task/secret.json") == "File not found: <path>"
    assert (
        _verdict_excerpt(
            json.dumps(
                {
                    "exception_type": "KeyError",
                    "message_head": "must not expose data",
                    "frames": [{"filename": "/private/task/file.py", "line": 1}],
                }
            )
        )
        == "KeyError: candidate execution failed"
    )


@pytest.mark.parametrize("authority", ["search", "promotion", "final_held_out"])
def test_arc_correct_requires_all_cases_not_just_successful_execution(authority):
    task = {"id": "arc_agi_2", "authority": authority}
    assert not _correctness(task, {"combined_score": 0.0, "runs_successfully": 1.0}, False)[0]
    metrics = {"combined_score": 1.0, "train_pass_at_2_score": 1.0}
    assert _correctness(task, metrics, False)[0]
    assert not _correctness(task, metrics, True)[0]
