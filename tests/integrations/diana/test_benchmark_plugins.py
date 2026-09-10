"""Offline contract tests for evaluator-owned benchmark plugins."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from alphadiana.benchmarks.base import BenchmarkTask
from alphadiana.harness.direct_llm import DirectLLMAgent

from alphahebe.integrations.diana.benchmarks import ale_bench, evox_problems, hle_verified


def response(answer, *, raw_output=""):
    return SimpleNamespace(answer=answer, raw_output=raw_output)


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
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"correct": true}'}}]}

    def post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return JudgeResponse()

    monkeypatch.setattr(hle_verified, "_requests", SimpleNamespace(post=post))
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
    assert seen["headers"] == {"Authorization": "Bearer secret"}
    assert "secret" not in str(seen["json"])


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
                overall_relative_score=40,
                overall_judge_result=SimpleNamespace(value="ACCEPTED"),
            )

        def public_eval(self, code, **kwargs):
            assert code == ("#include <iostream>\nint main() { std::cout << 0; return 0; }")
            assert kwargs["code_language"] == "cpp20"
            return self.result()

        def private_eval(self, code, **kwargs):
            assert code == ("#include <iostream>\nint main() { std::cout << 0; return 0; }")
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
        "```cpp\n#include <iostream>\nint main() { std::cout << 0; return 0; }\n```",
    )
    assert agent_response.answer == "0"
    result = scorer.score(task, agent_response)
    assert result.correct and result.score == 0.75
    assert result.metadata["evaluation_mode"] == "private"
    assert sessions[0].closed

    public_scorer = ale_bench.ALEBenchScorer()
    public_scorer.setup({"evaluation_mode": "public"})
    public_result = public_scorer.score(task, agent_response)
    assert public_result.correct and public_result.score == 20.0
    assert public_result.metadata["relative_score"] == 40
    assert sessions[1].closed


def test_ale_public_invalid_result_ranks_below_large_valid_minimum(monkeypatch):
    results = iter(
        [
            SimpleNamespace(
                overall_absolute_score=2_000_000_000,
                overall_relative_score=100,
                overall_judge_result=SimpleNamespace(value="ACCEPTED"),
            ),
            SimpleNamespace(
                overall_absolute_score=1,
                overall_relative_score=0,
                overall_judge_result=SimpleNamespace(value="WRONG_ANSWER"),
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

    assert valid.correct and valid.score == 100.0
    assert not invalid.correct
    assert invalid.score < valid.score
    assert invalid.score < 0


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_evox_problem_uses_pinned_tree_and_protected_evaluator(monkeypatch, tmp_path):
    root = tmp_path / "skydiscover-checkout"
    problem = root / "benchmarks" / "fixture"
    package = root / "skydiscover"
    evaluation = package / "evaluation"
    problem.mkdir(parents=True)
    evaluation.mkdir(parents=True)
    (problem / "initial_program.py").write_text("seed = 1\n")
    (problem / "evaluator.py").write_text("PROTECTED = 'evaluator-only'\n")
    (problem / "config.yaml").write_text(
        "prompt:\n  system_message: Improve the score.\nevaluator:\n  cascade_evaluation: false\n"
    )
    (package / "__init__.py").write_text("")
    (package / "config.py").write_text(
        "class EvaluatorConfig:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.__dict__.update(kwargs)\n"
    )
    (evaluation / "__init__.py").write_text(
        "class Result:\n"
        "    metrics = {'combined_score': 1.25}\n"
        "    artifacts = {'status': 'success'}\n"
        "class Evaluator:\n"
        "    async def evaluate_program(self, source, program_id, mode='train'):\n"
        "        assert source == "
        "'def evaluate():\\n    result = 10\\n    return result'\n"
        "        assert mode == 'train'\n"
        "        return Result()\n"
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
    scorer.setup({})
    try:
        agent_response = direct_llm_response(
            monkeypatch,
            task,
            "```python\ndef evaluate():\n    result = 10\n    return result\n```",
        )
        assert agent_response.answer == "10"
        result = scorer.score(task, agent_response)
    finally:
        for name in list(sys.modules):
            if name == "skydiscover" or name.startswith("skydiscover."):
                sys.modules.pop(name, None)
    assert result.correct and result.score == 1.25
    assert result.metadata["mode"] == "train"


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
