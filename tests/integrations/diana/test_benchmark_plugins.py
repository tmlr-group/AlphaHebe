"""Offline contract tests for evaluator-owned benchmark plugins."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from alphadiana.benchmarks.base import BenchmarkTask

from alphahebe.integrations.diana.benchmarks import ale_bench, evox_problems, hle_verified


def response(answer):
    return SimpleNamespace(answer=answer)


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
                overall_relative_score=0.4,
                overall_judge_result=SimpleNamespace(value="ACCEPTED"),
            )

        def public_eval(self, code, **kwargs):
            assert code == "int main() {}"
            assert kwargs["code_language"] == "cpp20"
            return self.result()

        def private_eval(self, code, **kwargs):
            assert code == "int main() {}"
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
    result = scorer.score(task, response("```cpp\nint main() {}\n```"))
    assert result.correct and result.score == 0.75
    assert result.metadata["evaluation_mode"] == "private"
    assert sessions[0].closed

    public_scorer = ale_bench.ALEBenchScorer()
    public_scorer.setup({"evaluation_mode": "public"})
    public_result = public_scorer.score(task, response("int main() {}"))
    assert public_result.correct and public_result.score == 6.0
    assert sessions[1].closed


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_evox_problem_uses_pinned_tree_and_protected_evaluator(tmp_path):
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
        "        assert source == 'seed = 2'\n"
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
        result = scorer.score(task, response("```python\nseed = 2\n```"))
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
