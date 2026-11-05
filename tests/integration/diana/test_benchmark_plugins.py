"""Consumer-owned training feedback; evaluator contracts live in Diana."""

import json
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.benchmarks import ale_feedback as ale_bench


def test_ale_training_feedback_exposes_public_verdict_only(tmp_path):
    from alphahebe.integrations.diana.execution import EvaluationEnvelope

    reference = "diana://" + "a" * 32
    result_dir = tmp_path / ("a" * 32)
    result_dir.mkdir()
    (result_dir / "result.json").write_text(
        json.dumps(
            {
                "runtime": {"pinned": True},
                "records": [
                    {
                        "task_id": "ale_bench_public",
                        "sample_index": 0,
                        "problem": "public statement",
                        "predicted": "source code",
                        "trajectory": [{"role": "assistant", "content": "source code"}],
                        "score": 0.5,
                        "score_metadata": {
                            "evaluation_mode": "public",
                            "judge_result": "ACCEPTED",
                            "absolute_score": 10,
                            "score_type": "maximize",
                            "private_seeds": [99],
                        },
                    }
                ],
            }
        )
    )
    evidence = SimpleNamespace(
        artifact_digest="b" * 64,
        score=0.5,
        rewards=(0.5,),
        trajectory_refs=(reference,),
    )
    collector = SimpleNamespace(authority="search", evidence={"C0": evidence})
    executor = SimpleNamespace(
        root=tmp_path,
        runtime={"pinned": True},
        envelope=EvaluationEnvelope(
            {
                "benchmark_name": "ale_bench",
                "scorer_name": "ale_bench",
                "scorer_config": {"evaluation_mode": "public"},
            }
        ),
    )
    projector = ale_bench.ALEBenchTrainingFeedback(collector, executor)
    feedback = projector(SimpleNamespace(candidate_id="C0", artifact_digest="b" * 64, score=0.5))
    assert feedback["per_task"] == {"ale_bench_public": 0.5}
    assert feedback["examples"][0]["judge_result"] == "ACCEPTED"
    assert "private_seeds" not in json.dumps(feedback)
    assert "source code" not in json.dumps(feedback)

    executor.envelope = EvaluationEnvelope(
        {
            "benchmark_name": "ale_bench",
            "scorer_name": "ale_bench",
            "scorer_config": {"evaluation_mode": "private"},
        }
    )
    with pytest.raises(ValueError, match="public"):
        ale_bench.ALEBenchTrainingFeedback(collector, executor)
