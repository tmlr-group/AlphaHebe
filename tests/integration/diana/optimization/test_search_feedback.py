"""Complete public tasks/programs retain the authorized trajectory projection."""

import json
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.benchmarks.ale_bench import (
    PiALEMetaHarnessFeedback,
    PublicALEPromptFeedback,
)
from alphahebe.integrations.diana.optimization.diagnosis import (
    DiagnosisFeedback,
    diagnosis_configuration,
)
from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.integrations.diana.optimization.search_feedback import TrainingFeedback
from alphahebe.optimization.evidence.search import SearchNoSubmission
from alphahebe.runs.search_journal import SearchJournal


@pytest.fixture
def projected_feedback(tmp_path):
    execution_id = "a" * 32
    directory = tmp_path / execution_id
    directory.mkdir()
    rows = [
        {
            "task_id": f"task-{index}",
            "sample_index": 0,
            "problem": f"Public task {index}: " + "p" * 1500,
            "predicted": "public prediction" * 1000,
            "score": 0,
            "ground_truth": "PRIVATE_GOLD",
            "metadata": "PRIVATE_SCORER_METADATA",
            "trajectory": [
                {
                    "role": "assistant",
                    "content": "Trying a tool",
                    "thinking": "Public reasoning",
                    "metadata": "PRIVATE_STEP_METADATA",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "tool": "calc",
                            "input": {"x": 1},
                            "metadata": "PRIVATE_CALL_METADATA",
                        }
                    ],
                },
                {"role": "tool_result", "tool_use_id": "call-1", "content": "2"},
                {"role": "assistant", "content": "[ASSISTANT] result"},
            ],
        }
        for index in range(2)
    ]
    runtime = {"image": "fixture-pin"}
    (directory / "result.json").write_text(json.dumps({"runtime": runtime, "records": rows}))
    evidence = SimpleNamespace(
        candidate_id="candidate",
        artifact_digest="b" * 64,
        score=0,
        trajectory_refs=(f"diana://{execution_id}",),
        rewards=(0, 0),
    )
    collector = SimpleNamespace(authority="search", evidence={"candidate": evidence})
    return (
        TrainingFeedback(collector, SimpleNamespace(root=tmp_path, runtime=runtime)),
        evidence,
        rows,
    )


@pytest.mark.parametrize("variant", ["cap", "short", "error", "scored", "source"])
def test_pi_ale_feedback_only_skips_unscored_turn_cap(projected_feedback, variant):
    feedback, evidence, rows = projected_feedback
    feedback.executor.agent = {"config": {"max_turns": 3}}
    row = rows[0]
    row.update(
        finish_reason="length",
        predicted="",
        error=None,
        score_status="valid_scored",
        score_metadata={},
        trajectory=[{"role": "assistant"}] * 3,
    )
    if variant == "short":
        row["trajectory"].pop()
    elif variant == "error":
        row["error"] = "worker failed"
    elif variant == "scored":
        row["score_metadata"] = {"judge_result": "WRONG_ANSWER"}
    elif variant == "source":
        row["predicted"] = "int main() {}"
    evidence.rewards = (0,)
    result = feedback.executor.root / ("a" * 32) / "result.json"
    result.write_text(json.dumps({"runtime": feedback.executor.runtime, "records": [row]}))
    projector = PiALEMetaHarnessFeedback(feedback.collector, feedback.executor)
    if variant == "cap":
        with pytest.raises(SearchNoSubmission, match="3-call limit"):
            projector(evidence)
    else:
        assert projector(evidence)["per_task"] == {"task-0": 0}


def test_public_ale_prompt_feedback_exposes_official_cost_without_private_metadata(
    projected_feedback,
):
    feedback, evidence, rows = projected_feedback
    feedback.executor.envelope = SimpleNamespace(
        configuration={
            "benchmark_name": "ale_bench",
            "scorer_name": "ale_bench",
            "scorer_config": {"evaluation_mode": "public"},
        }
    )
    rows[0]["score_metadata"] = {
        "evaluation_mode": "public",
        "judge_result": "ACCEPTED",
        "absolute_score": 49649610,
        "unrelated": "PRIVATE_METADATA",
    }
    result = feedback.executor.root / ("a" * 32) / "result.json"
    result.write_text(json.dumps({"runtime": feedback.executor.runtime, "records": rows}))
    projector = PublicALEPromptFeedback(feedback.collector, feedback.executor)
    outcome = projector(evidence)["outcome_summary"]
    assert "lower is better" not in outcome["metric"]
    assert "original task's scoring direction" in outcome["metric"]
    assert outcome["verdicts"] == [
        {
            "task_id": "task-0",
            "sample_index": 0,
            "judge_result": "ACCEPTED",
            "absolute_score": 49649610,
        },
        {"task_id": "task-1", "sample_index": 0, "judge_result": None, "absolute_score": None},
    ]
    assert "PRIVATE_METADATA" not in json.dumps(projector(evidence))
    rows[0]["score_metadata"]["evaluation_mode"] = "private"
    result.write_text(json.dumps({"runtime": feedback.executor.runtime, "records": rows}))
    with pytest.raises(ValueError, match="Non-public ALE verdict"):
        projector(evidence)


def test_pi_ale_feedback_converts_failed_candidate_to_no_submission(projected_feedback):
    feedback, evidence, _ = projected_feedback
    evidence.status = "failed"
    evidence.error = "AlphaDiana execution failed (PodmanError); private run secret"
    feedback.collector.execution_id_for = lambda candidate_id: "c" * 32
    projector = PiALEMetaHarnessFeedback(feedback.collector, feedback.executor)

    with pytest.raises(SearchNoSubmission, match="PodmanError") as raised:
        projector(evidence)

    assert "secret" not in str(raised.value)
    assert "execution=" + ("c" * 32) in str(raised.value)


def test_full_trace_preserves_long_task_tools_and_late_events(projected_feedback):
    feedback, evidence, rows = projected_feedback
    reflection = feedback(evidence)
    full = feedback.diagnostic_traces(evidence)
    assert reflection["traces"][0]["problem"] == rows[0]["problem"]
    assert reflection["traces"][0]["predicted"] == rows[0]["predicted"]
    assert reflection["projection"]["truncated"] is True
    assert "[ASSISTANT] result" not in json.dumps(reflection)
    assert full[0].task == rows[0]["problem"]
    assert "[ASSISTANT] result" in full[0].raw_trajectory
    assert '"tool_use_id": "call-1"' in full[0].raw_trajectory
    assert '"thinking": "Public reasoning"' in full[0].raw_trajectory
    for private in (
        "PRIVATE_GOLD",
        "PRIVATE_SCORER_METADATA",
        "PRIVATE_STEP_METADATA",
        "PRIVATE_CALL_METADATA",
    ):
        assert private not in json.dumps(reflection)
        assert all(private not in trace.raw_trajectory for trace in full)


def test_diagnosis_judges_full_trace_and_resumes_without_calls(
    tmp_path, monkeypatch, projected_feedback
):
    from alphahebe.integrations.adamast import backend
    from tests.integration.adamast.test_adamast_backend import _Api

    base, evidence, _ = projected_feedback
    api = _Api()
    monkeypatch.setattr(backend, "_load_adamast_api", lambda: api)
    config, limits, identity = diagnosis_configuration(
        {"provider": "openai", "model": "test-model"}
    )
    path = tmp_path / "diagnosis-calls.json"

    def compose(resume):
        return DiagnosisFeedback(
            base,
            tmp_path / "state",
            SearchJournal(path, {"diagnosis": identity}, resume=resume),
            config,
            limits,
            trace_provider=base.diagnostic_traces,
        )

    first = compose(False)(evidence)
    assert first["diagnosis"]["status"] == "complete"
    assert first["diagnosis"]["code_ids"] == ["MAST-1"]
    assert first["diagnosis"]["distinct_tasks"] == 2
    assert "[ASSISTANT] result" in first["diagnosis"]["text"]
    assert len(api.recorded) == 2
    assert compose(True)(evidence) == first
    assert len(api.recorded) == 2


def test_aflow_rejects_diagnosis_before_creating_output(tmp_path):
    config = {
        "method": "aflow",
        "artifact": {},
        "search": {},
        "promotion": {},
        "max_trials": 2,
        "optimizer": {"root": "trusted", "diagnosis": {}},
    }
    with pytest.raises(ValueError, match="only for GEPA and Meta-Harness"):
        run(config, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    "trajectory", [{"metadata": "PRIVATE"}, ["PRIVATE"], [{"tool_calls": "PRIVATE"}]]
)
def test_malformed_trajectory_cannot_bypass_public_projection(projected_feedback, trajectory):
    base, evidence, rows = projected_feedback
    rows[0]["trajectory"] = trajectory
    path = base.executor.root / ("a" * 32) / "result.json"
    path.write_text(json.dumps({"runtime": base.executor.runtime, "records": rows}))
    with pytest.raises(ValueError, match="Diana"):
        base(evidence)


@pytest.mark.parametrize("scorer", ["numeric", "ale_bench", "evox_native"])
def test_scored_feedback_is_benchmark_independent_and_drops_private_fields(
    projected_feedback, scorer
):
    from alphahebe.integrations.diana.optimization.search_feedback import ScoredTrainingFeedback

    base, evidence, rows = projected_feedback
    base.executor.envelope = SimpleNamespace(configuration={"scorer_name": scorer})
    for row in rows:
        row["correct"] = False
        row["score_metadata"] = {
            "metrics": {"quality": 0.25, "private_metric": 42},
            "candidate_error": "Candidate failed a public check",
            "candidate_error_truncated": True,
            "packing_geometry": {"private_or_task_specific": "PRIVATE_GEOMETRY"},
            "private": "PRIVATE_METADATA",
        }
    result = base.executor.root / ("a" * 32) / "result.json"
    result.write_text(json.dumps({"runtime": base.executor.runtime, "records": rows}))
    projector = ScoredTrainingFeedback(base.collector, base.executor, metric_keys=("quality",))
    projected = projector(evidence)
    assert projected["per_task"] == {"task-0": 0, "task-1": 0}
    assert len(projected["examples"]) == len(projected["evidence_ids"]) == 2
    for example in projected["examples"]:
        assert example["metrics"] == {"quality": 0.25}
        assert example["candidate_error"] == "Candidate failed a public check"
        assert example["candidate_error_truncated"] is True
        assert example["evidence_id"] in projected["evidence_ids"]
        assert "packing_geometry" not in example
    assert "PRIVATE" not in json.dumps(projected)
    assert "packing_geometry" not in projector.identity
    assert projector.identity["schema"] == "alphahebe.scored-training-feedback.v1"


@pytest.mark.parametrize("value", [True, float("inf"), float("nan"), "0.5"])
def test_scored_feedback_rejects_invalid_selected_metrics(projected_feedback, value):
    from alphahebe.integrations.diana.optimization.search_feedback import ScoredTrainingFeedback

    base, evidence, rows = projected_feedback
    for row in rows:
        row["correct"] = False
        row["score_metadata"] = {"metrics": {"quality": value}}
    result = base.executor.root / ("a" * 32) / "result.json"
    result.write_text(json.dumps({"runtime": base.executor.runtime, "records": rows}))
    projector = ScoredTrainingFeedback(base.collector, base.executor, metric_keys=("quality",))
    with pytest.raises(ValueError, match="finite numbers"):
        projector(evidence)


def test_scored_feedback_checks_authority_and_record_identity(projected_feedback):
    from alphahebe.integrations.diana.optimization.search_feedback import ScoredTrainingFeedback

    base, evidence, _ = projected_feedback
    with pytest.raises(ValueError, match="Only search"):
        ScoredTrainingFeedback(SimpleNamespace(authority="promotion"), base.executor)
    projector = ScoredTrainingFeedback(base.collector, base.executor)
    with pytest.raises(ValueError, match="recorded training execution"):
        projector(SimpleNamespace(candidate_id="candidate", artifact_digest="wrong", score=0))


def test_causal_trace_feedback_preserves_late_steps_and_runtime_without_private_leaks(
    projected_feedback,
):
    from alphahebe.integrations.diana.optimization.search_feedback import CausalTraceFeedback

    base, evidence, rows = projected_feedback
    row = rows[0]
    row["wall_time_sec"] = 901.4
    row["metadata"] = {"exit_code": 124, "private_host_path": "/secret/path"}
    row["score_metadata"] = {
        "candidate_error": "AssertionError: expected 2 got 1",
        "private_key": "PRIVATE_SCORER_SECRET",
    }
    row["trajectory"] = [
        {"role": "user", "type": "message", "content": "Issue prompt"},
        {
            "role": "assistant",
            "type": "tool_use",
            "content": "grep",
            "tool_calls": [{"id": "c1", "tool": "grep", "input": {"q": "foo"}}],
        },
        {
            "role": "tool",
            "type": "tool_result",
            "name": "grep",
            "content": "hit",
            "is_error": False,
        },
        {"role": "assistant", "type": "message", "content": "LATE_FAILURE_STEP_VISIBLE"},
    ]
    evidence.rewards = (0,)
    result_path = base.executor.root / ("a" * 32) / "result.json"
    result_path.write_text(json.dumps({"runtime": base.executor.runtime, "records": [row]}))

    projector = CausalTraceFeedback(base.collector, base.executor, as_batch_item=True)
    projected = projector(evidence)
    assert not (set(projected) & {"task_id", "score", "evidence_id"})
    assert projected["status"] == "failed"
    assert projected["exit_code"] == 124
    assert projected["timed_out"] is True
    assert projected["wall_time_sec"] == 901.4
    assert projected["candidate_error"] == "AssertionError: expected 2 got 1"
    serialized = json.dumps(projected)
    assert "LATE_FAILURE_STEP_VISIBLE" in serialized
    for private in ("PRIVATE_GOLD", "/secret/path", "PRIVATE_SCORER_SECRET"):
        assert private not in serialized

    with pytest.raises(ValueError, match="Only search"):
        CausalTraceFeedback(SimpleNamespace(authority="promotion"), base.executor)


@pytest.mark.parametrize("limit", [1, 2, 3, 4])
def test_causal_trace_projection_enforces_small_message_limits(limit):
    from alphahebe.integrations.diana.optimization.search_feedback import _project_full_trajectory

    messages = [{"role": "assistant", "content": str(index)} for index in range(9)]
    projected = _project_full_trajectory(messages, max_messages=limit, max_value_chars=100)
    retained = [row for row in projected if "role" in row]
    assert len(retained) == limit
    assert retained[0]["content"] == "0"
    assert sum(row.get("omitted_middle_items", 0) for row in projected) == 9 - limit


def test_causal_trace_identity_distinguishes_batch_projection(projected_feedback):
    from alphahebe.integrations.diana.optimization.search_feedback import CausalTraceFeedback

    base, _, _ = projected_feedback
    full = CausalTraceFeedback(base.collector, base.executor)
    batch = CausalTraceFeedback(base.collector, base.executor, as_batch_item=True)
    assert full.identity != batch.identity
