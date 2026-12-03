"""Native ALE block dispatch, public-only carryover and saved-evidence refusal."""

import hashlib
import json
from dataclasses import replace
from uuid import uuid4

import pytest

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.benchmarks.ale_bench import revision_record
from alphahebe.integrations.diana.optimization.ale_evolution import (
    ALEConfigurationEvolutionExecutor,
    validate_ale_evolution,
)
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from tests.integration.diana.benchmarks.test_ale_revision_search import trial


def envelope():
    return EvaluationEnvelope(
        configuration={
            "benchmark_name": "ale_bench",
            "scorer_name": "ale_bench",
            "benchmark_config": {"problem_ids": ["example"], "lite_version": False},
            "num_samples": 1,
            "task_retries": 0,
            "ale_feedback": {"rounds": 3, "parallel_judges": 1},
        }
    )


def saved_execution(executor, payload, candidate_id, scores, direction):
    execution = uuid4().hex
    folder = executor.root / execution
    native = trial(direction, scores)
    sources = {}
    files = {}
    for index, event in enumerate(native["metadata"]["ale_feedback"]["rounds"], 1):
        if "public" not in event:
            continue
        source = f"// {candidate_id} {index}\r\nint main(){{return {index};}}\r\n"
        sources[index] = source
        sha = hashlib.sha256(source.encode()).hexdigest()
        event["source_sha256"] = event["public"]["source_sha256"] = sha
        for case in event["public"]["case_results"]:
            case.update(absolute_score=1, message=None)
        relative = f"sample/workspace/round-{index}/solution.cpp"
        path = folder / "traces" / execution / "artifacts" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source.encode())
        files[f"round-{index}/solution.cpp"] = relative
    native["artifact_manifest"] = {"files": {"workspace_files": files}}
    selected = native["metadata"]["ale_feedback"].get("selected_round")
    if selected:
        sha = native["metadata"]["ale_feedback"]["rounds"][selected - 1]["source_sha256"]
        native["score_metadata"]["source_sha256"] = sha
    # This deliberately unrelated private score must never choose the next input.
    native["score_metadata"]["absolute_score"] = 1_000_000
    projected = revision_record(native, 3)
    result = {"runtime": executor.runtime, "records": [projected]}
    write_json(folder / "result.json", result)
    trace = folder / "traces" / f"{execution}.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text(json.dumps(native) + "\n")
    return (
        ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=hashlib.sha256(payload.content).hexdigest(),
            evaluator_digest=executor.evaluator_digest,
            score=projected["score"],
            rewards=(projected["score"],) if selected else (),
            trajectory_refs=(f"diana://{execution}",),
            cost=ExecutionCost(model_calls=3),
        ),
        result,
        sources,
    )


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_cross_harness_public_best_and_resume_preserve_exact_source(
    tmp_path,
    monkeypatch,
    direction,
):
    inputs, outputs = [], []
    scores = [[1, 9, 3], [2, 4, 3], [5, 10, 6]]
    if direction == "minimize":
        scores = [[9, 1, 3], [2, 4, 3], [5, 0.5, 6]]

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        feedback = executor.envelope.configuration["ale_feedback"]
        assert feedback["solution_start"] == "best"
        initial = feedback.get("initial_solution")
        inputs.append(initial)
        if initial:
            assert set(initial) == {"task_id", "source", "public"}
            assert initial["public"]["evaluation_mode"] == "public"
            assert "1_000_000" not in str(initial)
        evidence, result, sources = saved_execution(
            executor,
            payload,
            candidate_id,
            scores[len(outputs)],
            direction,
        )
        outputs.append((evidence, sources))
        return evidence, result

    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    root = tmp_path / "search"
    executor = ALEConfigurationEvolutionExecutor(root, envelope())
    payload = DianaAgentConfigCodec().dump({"name": "direct", "version": "default", "config": {}})
    for number in range(3):
        # A new instance reads the retained evidence, rather than relying on RAM.
        executor = ALEConfigurationEvolutionExecutor(root, envelope())
        result = executor._execute_material(payload, {}, candidate_id=f"harness-{number}")
        assert result.cost.model_calls == 3
    assert inputs[0] is None
    assert inputs[1]["source"] == inputs[2]["source"] == outputs[0][1][2]
    assert executor._prior_solution()["initial_solution"]["source"] == outputs[2][1][2]
    assert len(outputs) * 3 == 9  # Carryover did not manufacture another solve.

    best_execution = executor._prior_solution()["execution"]
    path = root / best_execution / "traces" / f"{best_execution}.jsonl"
    path.write_text(path.read_text().replace('"absolute_score": 1000000', '"absolute_score": 7'))
    with pytest.raises(ValueError, match="changed"):
        executor._prior_solution()


def test_promotion_never_inherits_search_solution(tmp_path, monkeypatch):
    calls = []

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        calls.append(executor.envelope.configuration["ale_feedback"])
        evidence, result, _ = saved_execution(
            executor, payload, candidate_id, [1, 9, 2], "maximize"
        )
        return evidence, result

    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    executor = ALEConfigurationEvolutionExecutor(tmp_path, envelope(), inherit_solution=False)
    payload = DianaAgentConfigCodec().dump({"name": "direct", "version": "default", "config": {}})
    executor._execute_material(payload, {}, candidate_id="first")
    executor._execute_material(payload, {}, candidate_id="second")
    assert all("initial_solution" not in settings for settings in calls)
    assert all(settings["solution_start"] == "best" for settings in calls)
    assert not (tmp_path / "best-solution.json").exists()


@pytest.mark.parametrize("damage", ["source", "binding", "missing"])
def test_saved_state_refuses_tamper_before_next_dispatch(tmp_path, monkeypatch, damage):
    calls = []

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        calls.append(candidate_id)
        evidence, result, _ = saved_execution(
            executor, payload, candidate_id, [1, 9, 2], "maximize"
        )
        return evidence, result

    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    executor = ALEConfigurationEvolutionExecutor(tmp_path, envelope())
    payload = DianaAgentConfigCodec().dump({"name": "direct", "version": "default", "config": {}})
    executor._execute_material(payload, {}, candidate_id="first")
    if damage == "source":
        path = next(tmp_path.glob("*/traces/*/artifacts/**/round-2/solution.cpp"))
        path.write_bytes(b"modified")
    elif damage == "binding":
        cfg = dict(envelope().configuration)
        cfg["benchmark_config"] = {"problem_ids": ["different"]}
        executor = ALEConfigurationEvolutionExecutor(
            tmp_path, replace(envelope(), configuration=cfg)
        )
    else:
        (tmp_path / "best-solution.json").unlink()
    with pytest.raises(ValueError):
        executor._execute_material(payload, {}, candidate_id="must-not-dispatch")
    assert calls == ["first"]


@pytest.mark.parametrize("bad", ["rounds", "tasks", "injection"])
def test_ale_policy_requires_native_task_boundary(bad):
    cfg = {"solution_start": "best", "search": {"configuration": dict(envelope().configuration)}}
    if bad == "rounds":
        cfg["solution_rounds"] = 3
    elif bad == "tasks":
        cfg["search"]["configuration"]["benchmark_config"] = {"problem_ids": ["a", "b"]}
    else:
        cfg["search"]["configuration"]["ale_feedback"] = {"rounds": 3, "initial_solution": {}}
    with pytest.raises(ValueError):
        validate_ale_evolution(cfg)
