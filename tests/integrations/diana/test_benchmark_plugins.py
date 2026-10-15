"""Offline contract tests for evaluator-owned benchmark plugins."""

import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from alphadiana.benchmarks.base import BenchmarkTask
from alphadiana.harness.direct_llm import DirectLLMAgent

from alphahebe.integrations.diana.benchmarks import ale_bench, evox_problems, hle_verified


def response(answer, *, raw_output="", metadata=None):
    return SimpleNamespace(answer=answer, raw_output=raw_output, metadata=metadata or {})


def direct_llm_response(monkeypatch, task, raw_output):
    agent = DirectLLMAgent()
    agent.setup(
        {
            "model": "fixture",
            "api_base": "https://model.invalid/v1",
            "stream": False,
            "capture_logprobs": False,
            "max_tokens": 64,
            "max_retries": 0,
        }
    )
    monkeypatch.setattr(
        agent,
        "_call_non_streaming",
        lambda _request: (raw_output, "stop", {}, "", []),
    )
    return agent.solve(task)


def test_hle_verified_loads_images_filters_and_hides_answers(monkeypatch):
    loaded = {}
    rows = [
        {
            "id": "one",
            "question": "Pick one",
            "answer": "B",
            "answer_type": "multipleChoice",
            "category": "math",
            "image": "data:image/png;base64,aW1hZ2U=",
        },
        {
            "id": "two",
            "question": "Name it",
            "answer": "Answer",
            "answer_type": "exactMatch",
            "category": "history",
            "image": None,
        },
    ]

    def load_dataset(*args, **kwargs):
        loaded.update(args=args, kwargs=kwargs)
        return rows

    monkeypatch.setattr(hle_verified, "load_dataset_with_retry", load_dataset)
    tasks = hle_verified.HLEVerifiedBenchmark().load_tasks({"answer_types": ["multipleChoice"]})
    assert len(tasks) == 1
    assert tasks[0].ground_truth == "B"
    assert loaded["kwargs"] == {
        "split": "train",
        "revision": "0bc83643672d4f68a5f89998617a639d85e7318b",
        "streaming": False,
    }
    assert tasks[0].attachments == {"image_1": b"image", "image_1_mime": b"image/png"}
    assert "B" not in tasks[0].problem

    scorer = hle_verified.HLEVerifiedScorer()
    scorer.setup({})
    result = scorer.score(tasks[0], response("The final answer is (b)."))
    assert result.correct and result.score == 1.0


def test_hle_verified_reuses_diana_exact_match_choice_handling():
    scorer = hle_verified.HLEVerifiedScorer()
    scorer.setup({})
    task = BenchmarkTask(
        "hle_verified_choice",
        "Pick one",
        "B",
        {"answer_type": "multipleChoice", "category": "fixture"},
    )

    assert scorer.score(task, response("(B)")).correct
    assert scorer.score(task, response(r"\boxed{B}")).correct

    task.ground_truth = "C"
    result = scorer.score(
        task,
        response("Answer: Cannot determine from the information given."),
    )
    assert not result.correct
    assert result.score == 0.0


def test_hle_verified_uses_semantic_judge_without_leaking_key(monkeypatch):
    seen = {}

    class JudgeResponse:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"correct": true, "rationale": "equivalent"}'},
                    }
                ]
            }

    def post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return JudgeResponse()

    monkeypatch.setattr("alphadiana.scorer.llm_judge._requests", SimpleNamespace(post=post))
    scorer = hle_verified.HLEVerifiedScorer()
    scorer.setup({"api_key": "secret", "api_base": "https://judge.invalid/v1"})
    task = BenchmarkTask(
        "hle_verified_one",
        "What is one half?",
        "0.5",
        {"answer_type": "exactMatch", "category": "math"},
    )
    result = scorer.score(task, response("50 percent"))
    assert result.correct and result.score == 1.0
    assert seen["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer secret",
    }
    assert "secret" not in str(seen["json"])


def test_hle_verified_reuses_diana_transient_error_retries(monkeypatch):
    calls = []

    class JudgeResponse:
        headers = {}

        def __init__(self, status_code, content=None):
            self.status_code = status_code
            self._content = content

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return {"choices": [{"finish_reason": "stop", "message": {"content": self._content}}]}

    responses = iter(
        [
            JudgeResponse(502),
            JudgeResponse(200, '{"correct": true, "rationale": "equivalent"}'),
        ]
    )

    def post(*args, **kwargs):
        calls.append((args, kwargs))
        return next(responses)

    monkeypatch.setattr("alphadiana.scorer.llm_judge._requests", SimpleNamespace(post=post))
    monkeypatch.setattr(time, "sleep", lambda _delay: None)
    monkeypatch.setattr("random.uniform", lambda _start, _end: 0.0)
    scorer = hle_verified.HLEVerifiedScorer()
    scorer.setup({"api_key": "secret", "api_base": "https://judge.invalid/v1"})
    task = BenchmarkTask(
        "hle_verified_retry",
        "What is one half?",
        "0.5",
        {"answer_type": "exactMatch", "category": "math"},
    )

    result = scorer.score(task, response("50 percent"))

    assert result.correct and result.score == 1.0
    assert result.rationale == "equivalent"
    assert len(calls) == 2


def test_hle_verified_exhausted_judge_failure_is_invalid_evidence(monkeypatch):
    calls = []

    class JudgeResponse:
        status_code = 502
        headers = {}

        def raise_for_status(self):
            raise RuntimeError("HTTP 502")

    def post(*args, **kwargs):
        calls.append((args, kwargs))
        return JudgeResponse()

    monkeypatch.setattr("alphadiana.scorer.llm_judge._requests", SimpleNamespace(post=post))
    monkeypatch.setattr(time, "sleep", lambda _delay: None)
    monkeypatch.setattr("random.uniform", lambda _start, _end: 0.0)
    scorer = hle_verified.HLEVerifiedScorer()
    scorer.setup({"api_key": "secret", "api_base": "https://judge.invalid/v1"})
    task = BenchmarkTask(
        "hle_verified_exhausted",
        "What is one half?",
        "0.5",
        {"answer_type": "exactMatch", "category": "math"},
    )
    agent_response = response("50 percent")

    with pytest.raises(hle_verified.HLEJudgeUnavailableError) as caught:
        scorer.score(task, agent_response)

    assert len(calls) == 3
    assert caught.value.metadata == {"error": "HTTP 502"}
    assert agent_response.metadata["hle_judge"] == {
        "valid_evaluation": False,
        "error": "HTTP 502",
    }


def test_ale_bench_loader_and_private_scorer_use_official_session(monkeypatch, tmp_path):
    data_root = tmp_path / "ale-data"
    data_root.mkdir()
    constraints = SimpleNamespace(time_limit=2, memory_limit=1024)
    problem = SimpleNamespace(
        statement="Optimize this.",
        constraints=constraints,
        statement_images={},
        metadata=SimpleNamespace(score_type="maximize"),
    )
    seeds = SimpleNamespace(public=[1, 2], private=[3, 4])
    data = SimpleNamespace(
        list_problem_ids=lambda **_: ["ahc999"],
        load_problem=lambda **_: (problem, seeds, None, None, data_root),
    )
    sessions = []

    class Session:
        public_seeds = [1, 2]
        _private_seeds = [3, 4]

        @staticmethod
        def result():
            return SimpleNamespace(
                overall_absolute_score=12,
                overall_relative_score=None,
                overall_judge_result=SimpleNamespace(value="ACCEPTED"),
                allow_score_non_ac=False,
                case_results=[SimpleNamespace(judge_result=SimpleNamespace(value="ACCEPTED"))],
            )

        def public_eval(self, code, **kwargs):
            assert code == (
                "#include <iostream>\n"
                "int main() {\n"
                "    int answer = 42;\n"
                "    std::cout << answer;\n"
                "    return 0;\n"
                "}"
            )
            assert kwargs["code_language"] == "cpp20"
            return self.result()

        def private_eval(self, code, **kwargs):
            assert code == (
                "#include <iostream>\n"
                "int main() {\n"
                "    int answer = 42;\n"
                "    std::cout << answer;\n"
                "    return 0;\n"
                "}"
            )
            assert kwargs["code_language"] == "cpp20"
            return self.result(), 3, 0.75

        def close(self):
            self.closed = True

    def start(**kwargs):
        assert kwargs["problem_id"] == "ahc999"
        session = Session()
        sessions.append(session)
        return session

    fake_ale = SimpleNamespace(start=start)
    monkeypatch.setattr(ale_bench, "_require_ale_bench", lambda: (fake_ale, data))
    monkeypatch.setattr(ale_bench, "_package_version", lambda: "fixture")

    task = ale_bench.ALEBenchBenchmark().load_tasks(
        {"problem_ids": ["ahc999"], "lite_version": True}
    )[0]
    assert not data_root.exists()
    assert "[3, 4]" not in str(task.metadata)
    scorer = ale_bench.ALEBenchScorer()
    scorer.setup({"evaluation_mode": "private"})
    agent_response = direct_llm_response(
        monkeypatch,
        task,
        "```cpp\n#include <iostream>\n"
        "int main() {\n"
        "    int answer = 42;\n"
        "    std::cout << answer;\n"
        "    return 0;\n"
        "}\n```",
    )
    assert agent_response.answer == "42;"
    result = scorer.score(task, agent_response)
    assert result.correct and result.score == 0.75
    assert result.metadata["evaluation_mode"] == "private"
    assert sessions[0].closed

    public_scorer = ale_bench.ALEBenchScorer()
    public_scorer.setup({"evaluation_mode": "public"})
    public_result = public_scorer.score(task, agent_response)
    assert public_result.correct and 0.0 < public_result.score < 1.0
    assert public_result.metadata["absolute_score"] == 12
    assert public_result.metadata["relative_score"] is None
    assert sessions[1].closed


def test_ale_public_invalid_result_ranks_below_large_valid_minimum(monkeypatch):
    results = iter(
        [
            SimpleNamespace(
                overall_absolute_score=2_000_000_000,
                overall_relative_score=None,
                overall_judge_result=SimpleNamespace(value="ACCEPTED"),
                allow_score_non_ac=False,
                case_results=[SimpleNamespace(judge_result=SimpleNamespace(value="ACCEPTED"))],
            ),
            SimpleNamespace(
                overall_absolute_score=1,
                overall_relative_score=None,
                overall_judge_result=SimpleNamespace(value="WRONG_ANSWER"),
                allow_score_non_ac=False,
                case_results=[SimpleNamespace(judge_result=SimpleNamespace(value="WRONG_ANSWER"))],
            ),
        ]
    )

    class Session:
        public_seeds = [1]
        _private_seeds = [2]

        def public_eval(self, _code, **_kwargs):
            return next(results)

        def close(self):
            pass

    fake_ale = SimpleNamespace(start=lambda **_: Session())
    monkeypatch.setattr(ale_bench, "_require_ale_bench", lambda: (fake_ale, None))
    monkeypatch.setattr(ale_bench, "_package_version", lambda: "fixture")
    task = BenchmarkTask(
        "ale_bench_min",
        "Minimize",
        "<protected ALE-Bench evaluator>",
        {
            "problem_id": "ahc999",
            "lite_version": True,
            "code_language": "cpp20",
            "judge_version": "202301",
            "ale_bench_version": "fixture",
            "score_type": "minimize",
            "public_seed_count": 1,
            "public_seeds_digest": ale_bench._digest_values([1]),
            "private_seeds_digest": ale_bench._digest_values([2]),
        },
    )
    scorer = ale_bench.ALEBenchScorer()
    scorer.setup({"evaluation_mode": "public"})

    valid = scorer.score(task, response("int main() { return 0; }"))
    invalid = scorer.score(task, response("int main() { return 0; }"))

    assert valid.correct and valid.score > 0
    assert not invalid.correct
    assert invalid.score < valid.score
    assert invalid.score < 0


def test_ale_public_scoring_uses_official_result_defaults(monkeypatch):
    result_module = pytest.importorskip("ale_bench.result")
    accepted_case = result_module.CaseResult(
        judge_result=result_module.JudgeResult.ACCEPTED,
        message="",
        absolute_score=6,
        execution_time=0.01,
        memory_usage=1024,
    )
    wrong_case = result_module.CaseResult(
        judge_result=result_module.JudgeResult.WRONG_ANSWER,
        message="",
        absolute_score=999,
        execution_time=0.01,
        memory_usage=1024,
    )
    results = iter(
        [
            result_module.Result(
                allow_score_non_ac=False,
                resource_usage=result_module.ResourceUsage(),
                case_results=[accepted_case, accepted_case],
            ),
            result_module.Result(
                allow_score_non_ac=True,
                resource_usage=result_module.ResourceUsage(),
                case_results=[
                    accepted_case.model_copy(update={"absolute_score": 12}),
                    wrong_case,
                ],
            ),
        ]
    )

    class Session:
        public_seeds = [1, 2]
        _private_seeds = [3]

        def public_eval(self, _code, **_kwargs):
            return next(results)

        def close(self):
            pass

    monkeypatch.setattr(
        ale_bench,
        "_require_ale_bench",
        lambda: (SimpleNamespace(start=lambda **_: Session()), None),
    )
    monkeypatch.setattr(ale_bench, "_package_version", lambda: "fixture")
    task = BenchmarkTask(
        "ale_bench_official_result",
        "Maximize",
        "<protected ALE-Bench evaluator>",
        {
            "problem_id": "ahc999",
            "lite_version": True,
            "code_language": "cpp20",
            "judge_version": "202301",
            "ale_bench_version": "fixture",
            "score_type": "maximize",
            "public_seed_count": 2,
            "public_seeds_digest": ale_bench._digest_values([1, 2]),
            "private_seeds_digest": ale_bench._digest_values([3]),
        },
    )
    scorer = ale_bench.ALEBenchScorer()
    scorer.setup({"evaluation_mode": "public"})

    accepted = scorer.score(task, response("int main() { return 0; }"))
    partial = scorer.score(task, response("int main() { return 0; }"))

    assert accepted.correct
    assert accepted.metadata["relative_score"] is None
    assert accepted.metadata["absolute_score"] == 12
    assert not partial.correct
    assert partial.score == accepted.score
    assert partial.metadata["allow_score_non_ac"] is True


def test_ale_public_scoring_never_rewards_compilation_errors(monkeypatch):
    """A submission that never ran must not outrank valid solutions.

    For minimize problems the bounded transform maps an absolute score of 0
    to the maximum reward; compilation and internal errors carry a score of
    0 that is explicitly not a measurement upstream, so they fall back to
    the configured failure score (issue #14 review finding).
    """
    result_module = pytest.importorskip("ale_bench.result")
    compilation_case = result_module.CaseResult(
        judge_result=result_module.JudgeResult.COMPILATION_ERROR,
        message="",
        absolute_score=0,
        execution_time=0.0,
        memory_usage=0,
    )
    accepted_case = result_module.CaseResult(
        judge_result=result_module.JudgeResult.ACCEPTED,
        message="",
        absolute_score=500,
        execution_time=0.01,
        memory_usage=1024,
    )
    results = iter(
        [
            result_module.Result(
                allow_score_non_ac=True,
                resource_usage=result_module.ResourceUsage(),
                case_results=[compilation_case, compilation_case],
            ),
            result_module.Result(
                allow_score_non_ac=True,
                resource_usage=result_module.ResourceUsage(),
                case_results=[accepted_case, accepted_case],
            ),
        ]
    )

    class Session:
        public_seeds = [1, 2]
        _private_seeds = [3]

        def public_eval(self, _code, **_kwargs):
            return next(results)

        def close(self):
            pass

    monkeypatch.setattr(
        ale_bench,
        "_require_ale_bench",
        lambda: (SimpleNamespace(start=lambda **_: Session()), None),
    )
    monkeypatch.setattr(ale_bench, "_package_version", lambda: "fixture")
    task = BenchmarkTask(
        "ale_bench_compilation_error",
        "0",
        "<protected ALE-Bench evaluator>",
        {
            "problem_id": "ahc999",
            "lite_version": True,
            "code_language": "cpp20",
            "judge_version": "202301",
            "ale_bench_version": "fixture",
            "score_type": "minimize",
            "public_seed_count": 2,
            "public_seeds_digest": ale_bench._digest_values([1, 2]),
            "private_seeds_digest": ale_bench._digest_values([3]),
        },
    )
    scorer = ale_bench.ALEBenchScorer()
    scorer.setup({"evaluation_mode": "public"})

    broken = scorer.score(task, response("int main() { syntax error }"))
    valid = scorer.score(task, response("int main() { return 0; }"))

    assert not broken.correct
    assert broken.score == scorer._failure_score
    assert broken.score < valid.score
    assert valid.score > 0


def test_ale_public_scoring_never_rewards_all_non_accepted_results(monkeypatch):
    """An empty accepted-case sum is not a measurement either.

    On minimize problems every non-AC judge result yields an upstream
    absolute score summed over zero accepted cases; without this guard the
    transform would rank a submission that timed out on every public seed
    as a perfect solution (round-36 review finding).
    """
    result_module = pytest.importorskip("ale_bench.result")
    timeout_case = result_module.CaseResult(
        judge_result=result_module.JudgeResult.TIME_LIMIT_EXCEEDED,
        message="",
        absolute_score=0,
        execution_time=10.0,
        memory_usage=1024,
    )
    accepted_case = result_module.CaseResult(
        judge_result=result_module.JudgeResult.ACCEPTED,
        message="",
        absolute_score=40,
        execution_time=0.01,
        memory_usage=1024,
    )
    results = iter(
        [
            result_module.Result(
                allow_score_non_ac=True,
                resource_usage=result_module.ResourceUsage(),
                case_results=[timeout_case, timeout_case],
            ),
            result_module.Result(
                allow_score_non_ac=True,
                resource_usage=result_module.ResourceUsage(),
                case_results=[accepted_case, accepted_case],
            ),
        ]
    )

    class Session:
        public_seeds = [1, 2]
        _private_seeds = [3]

        def public_eval(self, _code, **_kwargs):
            return next(results)

        def close(self):
            pass

    monkeypatch.setattr(
        ale_bench,
        "_require_ale_bench",
        lambda: (SimpleNamespace(start=lambda **_: Session()), None),
    )
    monkeypatch.setattr(ale_bench, "_package_version", lambda: "fixture")
    task = BenchmarkTask(
        "ale_bench_all_timeout",
        "0",
        "<protected ALE-Bench evaluator>",
        {
            "problem_id": "ahc999",
            "lite_version": True,
            "code_language": "cpp20",
            "judge_version": "202301",
            "ale_bench_version": "fixture",
            "score_type": "minimize",
            "public_seed_count": 2,
            "public_seeds_digest": ale_bench._digest_values([1, 2]),
            "private_seeds_digest": ale_bench._digest_values([3]),
        },
    )
    scorer = ale_bench.ALEBenchScorer()
    scorer.setup({"evaluation_mode": "public"})

    timed_out = scorer.score(task, response("while(true){}"))
    working = scorer.score(task, response("int main() { return 0; }"))

    assert not timed_out.correct
    assert timed_out.score == scorer._failure_score
    assert timed_out.score < working.score
    assert working.correct


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.mark.parametrize("containerized", [False, True])
@pytest.mark.parametrize(
    "metrics,artifacts,failure_status,error",
    [
        pytest.param({"combined_score": 1.25}, {"status": "success"}, None, None, id="success"),
        pytest.param({"error": 0.0, "timeout": True}, {}, "timeout", None, id="native-timeout"),
        pytest.param({"timeout": True}, {}, "timeout", None, id="timeout-only"),
        pytest.param({}, {"status": "timeout"}, "timeout", None, id="artifact-timeout"),
        pytest.param(
            {"combined_score": 1.25, "timeout": True},
            {},
            "timeout",
            None,
            id="timeout-with-score",
        ),
        pytest.param({"error": 0.0}, {}, "error", None, id="native-error"),
        pytest.param(
            {"combined_score": 1.25, "error": 0.0}, {}, "error", None, id="error-with-score"
        ),
        pytest.param(
            {},
            {"status": "error", "stderr": "protected evaluator detail"},
            "error",
            None,
            id="artifact-error",
        ),
        pytest.param(
            {}, {}, None, "EvoX Problems evaluator returned no combined_score", id="missing-score"
        ),
        pytest.param(
            {"combined_score": "nan"},
            {},
            None,
            "EvoX Problems evaluator returned a non-finite score",
            id="non-finite-score",
        ),
    ],
)
def test_evox_problem_uses_pinned_tree_and_protected_evaluator(
    monkeypatch, tmp_path, containerized, metrics, artifacts, failure_status, error
):
    root = tmp_path / "skydiscover-checkout"
    problem = root / "benchmarks" / "fixture"
    package = root / "skydiscover"
    evaluation = package / "evaluation"
    utils = package / "utils"
    problem.mkdir(parents=True)
    evaluation.mkdir(parents=True)
    utils.mkdir(parents=True)
    (problem / "initial_program.py").write_text("seed = 1\n")
    (problem / "evaluator.py").write_text("PROTECTED = 'evaluator-only'\n")
    if containerized:
        container = problem / "evaluator"
        container.mkdir()
        (container / "Dockerfile").write_text("FROM fixture\n")
        (container / "evaluate.sh").write_text("# protected evaluator-only\n")
    (problem / "config.yaml").write_text(
        "prompt:\n  system_message: Improve the score.\n"
        "evaluator:\n  timeout: 17\n  cascade_evaluation: false\n"
    )
    (package / "__init__.py").write_text("")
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
    (package / "config.py").write_text(
        "class EvaluatorConfig:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.__dict__.update(kwargs)\n"
    )
    (evaluation / "__init__.py").write_text(
        "class Result:\n"
        f"    metrics = {metrics!r}\n"
        f"    artifacts = {artifacts!r}\n"
        "instances = []\n"
        "class Evaluator:\n"
        "    def __init__(self):\n"
        "        self.closed = False\n"
        "        instances.append(self)\n"
        "    async def evaluate_program(self, source, program_id, mode='train'):\n"
        "        assert source == "
        "'def evaluate():\\n    result = 10\\n    return result'\n"
        "        assert mode == 'train'\n"
        "        return Result()\n"
        "    def close(self):\n"
        "        self.closed = True\n"
        "def create_evaluator(config, max_concurrent=1):\n"
        "    assert config.timeout == 17\n"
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

    task = evox_problems.EvoXProblemsBenchmark().load_tasks(
        {
            "repository_path": str(root),
            "revision": revision,
            "problems": [{"path": "benchmarks/fixture"}],
        }
    )[0]
    assert "seed = 1" in task.problem
    assert "evaluator-only" not in task.problem
    assert "evaluator-only" not in str(task.metadata)
    scorer = evox_problems.EvoXProblemsScorer()
    scorer.setup({"failure_score": -123.0})
    podman_calls = []

    def podman_evaluator(benchmark_dir, config, max_concurrent):
        podman_calls.append((benchmark_dir, max_concurrent))
        assert config.evaluation_file == benchmark_dir
        assert config.timeout == 17
        result = sys.modules["skydiscover.evaluation"].Evaluator()
        result.image_tag = "sha256:fixture"
        return result

    monkeypatch.setitem(
        sys.modules,
        "alphahebe.integrations.diana._internal.evox_podman",
        SimpleNamespace(PodmanEvaluator=podman_evaluator),
    )
    try:
        agent_response = direct_llm_response(
            monkeypatch,
            task,
            "```python\ndef evaluate():\n    result = 10\n    return result\n```",
        )
        assert agent_response.answer == "10"
        result = scorer.score(task, agent_response)
        assert sys.modules["skydiscover.evaluation"].instances[0].closed
    finally:
        for name in list(sys.modules):
            if name == "skydiscover" or name.startswith("skydiscover."):
                sys.modules.pop(name, None)
    assert result.predicted == "<submitted source>"
    assert "protected evaluator detail" not in str(result)
    assert "KeyError" not in result.rationale
    assert podman_calls == ([(str(problem / "evaluator"), 1)] if containerized else [])
    if error:
        assert not result.correct and result.score == -123.0
        assert result.metadata["error"] == error
        return
    if failure_status:
        assert not result.correct and result.score == -123.0
        assert result.metadata["status"] == failure_status
        assert result.rationale == result.metadata["error"]
        assert result.rationale == (
            "EvoX Problems evaluation timed out after 17s"
            if failure_status == "timeout"
            else "EvoX Problems evaluator reported an error"
        )
    else:
        assert result.correct and result.score == 1.25
    assert result.metadata["revision"] == revision
    assert result.metadata["mode"] == "train"
    assert result.metadata["metrics"] == metrics
    assert result.metadata["artifact_keys"] == sorted(artifacts)
    assert result.metadata["container_runtime"] == ("podman" if containerized else None)
    assert result.metadata["evaluator_image"] == ("sha256:fixture" if containerized else None)


def test_evox_problem_rejects_dirty_or_unpinned_checkout(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _git(root, "config", "user.name", "Fixture")
    marker = root / "tracked"
    marker.write_text("one")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture")
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    marker.write_text("two")
    with pytest.raises(ValueError, match="clean"):
        evox_problems.EvoXProblemsBenchmark().load_tasks(
            {"repository_path": str(root), "revision": revision, "problems": ["tracked"]}
        )
