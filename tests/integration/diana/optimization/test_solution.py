"""Fixed harnesses evolve solutions; private evaluation never steers search."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from alphadiana.benchmarks.base import BenchmarkTask, public_text_task
from alphadiana.harness.base import AgentResponse
from alphadiana.scorer.base import ScoreResult

from alphahebe.integrations.diana.optimization import solution
from alphahebe.workflows.baselines.unified import compile_config


def naive_plan():
    return compile_config(
        {
            "schema": "alphahebe.baseline-unified.v1",
            "method": "none",
            "mode": "baseline",
            "target": {
                "harness": "pi",
                "runtime": "process",
                "model": {"name": "fixture", "api_base": "http://localhost:1234/v1"},
                "config": {
                    "pi_bin": "/bin/true",
                    "process_root": "/tmp/fixture-process",
                    "timeout": 60,
                },
            },
            "artifact": {"kind": "none"},
            "measurement": {
                "benchmark": {
                    "name": "ale_bench",
                    "config": {"problem_ids": ["ahc027"]},
                    "timeout_seconds": None,
                    "scorer_config": {"submission_source": "response"},
                }
            },
        }
    )


@pytest.fixture
def fixture_runtime(monkeypatch):
    from alphadiana.benchmarks.registry import BenchmarkRegistry
    from alphadiana.harness.pi import agent as pi
    from alphadiana.scorer.registry import ScorerRegistry

    from alphahebe.integrations.diana.runtime import worker

    tasks = [
        BenchmarkTask(
            "ale_bench_ahc027", "Public statement", "SECRET ANSWER", {"private": "private-path"}
        )
    ]
    calls = SimpleNamespace(prompts=[], setups=[], scores=[], closed=0, validate=0)

    class Benchmark:
        def load_tasks(self, config):
            return copy.deepcopy(tasks)

        public_task = staticmethod(public_text_task)

    class Scorer:
        def setup(self, config):
            self.mode = config.get("evaluation_mode")

        def validate_task(self, task):
            calls.validate += 1

        def score(self, task, response):
            calls.scores.append((self.mode, response.answer))
            index = int(response.answer[-1])
            return ScoreResult(
                True,
                [0.2, 0.8, 0.1][index] if self.mode == "public" else -999,
                "SECRET ANSWER",
                response.answer,
                rationale="PRIVATE RATIONALE",
                metadata={"internal_metric": 123},
            )

        def teardown(self):
            calls.closed += 1

    class Pi:
        def setup(self, config):
            calls.setups.append(copy.deepcopy(config))

        def solve(self, task):
            assert task.ground_truth is None and "private" not in task.metadata
            assert "SECRET" not in task.problem and "PRIVATE" not in task.problem
            calls.prompts.append(task.problem)
            return AgentResponse(answer="solution" + str(len(calls.prompts) - 1))

        def teardown(self):
            calls.closed += 1

    monkeypatch.setattr(solution, "validate_target_config", lambda material: None)
    monkeypatch.setattr(pi, "PiAgent", Pi)
    monkeypatch.setitem(BenchmarkRegistry._registry, "ale_bench", Benchmark)
    monkeypatch.setitem(ScorerRegistry._registry, "ale_bench", Scorer)
    monkeypatch.setattr(
        worker,
        "_canonical_benchmark_bindings",
        lambda cfg: [
            (BenchmarkRegistry, "ale_bench", Benchmark),
            (ScorerRegistry, "ale_bench", Scorer),
        ],
    )
    monkeypatch.setattr(solution, "verify_runtime", lambda: {"fixture": True})
    monkeypatch.setattr(solution, "implementation_identity", lambda: {"fixture": True})
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-credential")
    return calls, Benchmark(), Scorer()


def test_fixed_solution_selects_public_best_and_final_scores_once(tmp_path, fixture_runtime):
    calls, _, _ = fixture_runtime
    plan = naive_plan()
    spec, settings, tools = solution.prepare_solution(plan, rounds=3)
    frozen = copy.deepcopy(settings)
    report = solution.run_solution(plan, spec, settings, tools, tmp_path / "fresh")
    assert settings == frozen
    assert [row[0] for row in calls.scores] == ["public"] * 3 + ["private"]
    assert calls.scores[-1][1] == "solution1"
    assert "solution0" in calls.prompts[1] and '"score": 0.2' in calls.prompts[1]
    assert "solution1" in calls.prompts[2] and "-999" not in calls.prompts[2]
    assert calls.setups == [calls.setups[0]] * 3
    assert calls.closed == 5 and calls.validate == 2
    assert report["tasks"][0]["final"]["score"] == -999
    assert len(list((tmp_path / "fresh/private/task-0000").glob("round-*.json"))) == 3
    with pytest.raises(FileExistsError):
        solution.run_solution(plan, spec, settings, tools, tmp_path / "fresh")
    assert len(calls.prompts) == 3


def test_invalid_solution_feedback_is_carried_forward(tmp_path, monkeypatch, fixture_runtime):
    calls, benchmark, scorer = fixture_runtime
    observed = []

    def score(task, response):
        observed.append(response.answer)
        return ScoreResult(len(observed) > 1, 0 if len(observed) == 1 else 1, None, response.answer)

    monkeypatch.setattr(scorer, "score", score)
    result, _ = solution._evolve(
        BenchmarkTask("id", "Task", "PRIVATE"), benchmark, scorer, {}, rounds=2, output=tmp_path
    )
    assert "solution0" in calls.prompts[1] and '"correct": false' in calls.prompts[1]
    assert result.answer == "solution1"


def test_no_valid_solution_never_dispatches_final(tmp_path, monkeypatch, fixture_runtime):
    calls, _, _ = fixture_runtime
    from alphadiana.scorer.registry import ScorerRegistry

    scorer = ScorerRegistry.get("ale_bench")
    monkeypatch.setattr(scorer, "score", lambda *args: ScoreResult(False, 0, None, None))
    plan = naive_plan()
    spec, settings, tools = solution.prepare_solution(plan, rounds=2)
    with pytest.raises(RuntimeError, match="No valid scored"):
        solution.run_solution(plan, spec, settings, tools, tmp_path / "failed")
    assert len(calls.prompts) == 2 and calls.closed == 4
    assert json.loads((tmp_path / "failed/status.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_round_budget_is_checked_before_any_effect(value):
    with pytest.raises(ValueError, match="solution rounds"):
        solution.prepare_solution(naive_plan(), rounds=value)


def test_feedback_excludes_private_fields_and_nonfinite_scores():
    result = ScoreResult(True, 1, "SECRET", "candidate", "PRIVATE", {"private": 22})
    assert solution._feedback(result) == {"score": 1, "correct": True}
    result.score = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        solution._feedback(result)


def test_solver_failure_closes_agent(tmp_path, monkeypatch, fixture_runtime):
    calls, benchmark, scorer = fixture_runtime
    from alphadiana.harness.pi.agent import PiAgent

    monkeypatch.setattr(PiAgent, "solve", lambda *a: (_ for _ in ()).throw(RuntimeError("fixture")))
    with pytest.raises(RuntimeError):
        solution._evolve(
            BenchmarkTask("id", "Task", None), benchmark, scorer, {}, rounds=2, output=tmp_path
        )
    assert calls.closed == 1


def test_apollo_tools_are_granted_and_receipts_checked_each_round(tmp_path, fixture_runtime):
    calls, benchmark, scorer = fixture_runtime
    scorer.setup({"evaluation_mode": "public"})
    receipts = []

    class Tools:
        identity = {"tool_ids": ["read", "write"]}

        def session(self, workspace):
            from pathlib import Path

            assert Path(workspace).is_dir()
            return {"server": {"cwd": workspace}}

        def check_receipt(self, metadata):
            receipts.append(metadata)

    solution._evolve(
        BenchmarkTask("id", "Task", None),
        benchmark,
        scorer,
        {},
        rounds=2,
        output=tmp_path,
        tools=Tools(),
    )
    assert len(receipts) == 2
    assert all("tool_session" in config for config in calls.setups)
