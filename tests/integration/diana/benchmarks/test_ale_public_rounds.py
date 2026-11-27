import json
import stat
from copy import deepcopy
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.benchmarks.ale_bench import public_rounds
from alphahebe.integrations.diana.runtime import provenance
from examples.text_opt_methods.harness_optimization.ale.rounds import measure_harness


def _record(*, direction="maximize", selected=2):
    rounds = []
    for number, raw in enumerate([7, 11, 11, 1, 6], 1):
        digest = str(number) * 64
        rounds.append(
            {
                "round": number,
                "finish_reason": "stop",
                "source_sha256": digest,
                "token_usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": number,
                    "private_metadata": "not a token count",
                },
                "wall_time_sec": 0.5,
                "native": {
                    "runtime_budgets": [
                        {"kind": "generation", "request": "not in the public projection"},
                        {"kind": "compaction"},
                    ],
                },
                "public": {
                    "evaluation_mode": "public",
                    "public_seed_count": 50,
                    "reported_case_count": 50,
                    "score_type": direction,
                    "absolute_score": raw,
                    "source_sha256": digest,
                    "judge_result": "ACCEPTED",
                    "allow_score_non_ac": True,
                    "case_results": [{"verdict": "ACCEPTED", "message": "judge log"}] * 50,
                },
            }
        )
    return {
        "task_id": "ale_bench_ahc008",
        "sample_index": 0,
        "task_metadata": {"score_type": direction},
        "metadata": {
            "ale_feedback": {"rounds": rounds, "outcome": "selected", "selected_round": selected}
        },
        "score_metadata": {
            "evaluation_mode": "private",
            "submission_source": "workspace",
            "judge_result": "ACCEPTED",
            "absolute_score": 812.5,
            "relative_score": 0.8,
            "rank": 10,
            "performance": 777,
            "source_sha256": str(selected) * 64,
            "private_case_count": 100,
            "reported_case_count": 100,
            "case_results": [{"message": "private detail"}] * 100,
        },
        "score": 10,
    }


def test_earliest_public_best_and_private_independence():
    row = _record()
    before = public_rounds(row, rounds=5)
    changed = deepcopy(row)
    changed.update(score=None, score_metadata={}, error={"type": "private judge failure"})
    changed["metadata"]["ale_feedback"]["judge_error"] = {
        "evaluation_mode": "private",
        "cases": ["do not disclose"],
    }
    assert public_rounds(changed, rounds=5) == before
    assert (before["selected_round"], before["search_reward"]) == (2, 11)
    assert (before["outcome"], before["direction"]) == ("eligible", "maximize")
    assert before["rounds"][1] == {
        "round": 2,
        "finish_reason": "stop",
        "outcome": "eligible",
        "source_sha256": "2" * 64,
        "raw_score": 11,
        "verdict": "ACCEPTED",
        "accepted_cases": 50,
        "reported_cases": 50,
        "verdict_counts": {"ACCEPTED": 50},
        "token_usage": {"prompt_tokens": 11, "completion_tokens": 2},
        "wall_time_sec": 0.5,
        "provider_requests_prepared": {"generation": 1, "compaction": 1},
    }
    row["metadata"]["ale_feedback"]["selected_round"] = 3
    with pytest.raises(ValueError, match="selection"):
        public_rounds(row, rounds=5)


def test_minimization_uses_raw_direction_and_accepts_unchanged_source_hash():
    row = _record(direction="minimize", selected=4)
    rounds = row["metadata"]["ale_feedback"]["rounds"]
    rounds[1]["source_sha256"] = rounds[0]["source_sha256"]
    rounds[1]["public"]["source_sha256"] = rounds[0]["source_sha256"]
    report = public_rounds(row, rounds=5)
    assert report["search_reward"] == -1
    assert report["selected_round"] == 4
    assert report["rounds"][0]["source_sha256"] == report["rounds"][1]["source_sha256"]


def test_no_submission_and_no_eligible_public_candidate_are_distinct():
    row = _record()
    feedback = row["metadata"]["ale_feedback"]
    first = feedback["rounds"][0]
    feedback["rounds"] = [
        {"round": number, "finish_reason": "length", "outcome": "no_submission"}
        for number in range(1, 6)
    ]
    feedback.update(outcome="no_submission", selected_round=None)
    report = public_rounds(row, rounds=5)
    assert report["search_reward"] is None
    assert report["outcome"] == "no_submission"
    assert report["direction"] == "maximize"
    first["public"].update(
        absolute_score=0,
        judge_result="COMPILATION_ERROR",
        case_results=[{"verdict": "COMPILATION_ERROR"}] * 50,
    )
    feedback["rounds"][0] = first
    with pytest.raises(ValueError, match="selection"):
        public_rounds(row, rounds=5)
    feedback["outcome"] = "no_eligible_public_candidate"
    report = public_rounds(row, rounds=5)
    assert report["search_reward"] is None
    assert report["outcome"] == "no_eligible_public_candidate"
    assert report["rounds"][0]["raw_score"] == 0
    assert report["rounds"][0]["outcome"] == "ineligible"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"evaluation_mode": "private"}, "judge evidence"),
        ({"reported_case_count": 49}, "judge evidence"),
        ({"case_results": [{"verdict": "ACCEPTED"}] * 49}, "judge evidence"),
        ({"judge_result": "INTERNAL_ERROR"}, "judge evidence"),
        ({"case_results": [{"verdict": "INTERNAL_ERROR"}] * 50}, "judge evidence"),
        ({"source_sha256": "b" * 64}, "judge evidence"),
        ({"score_type": "minimize"}, "direction"),
        ({"absolute_score": float("nan")}, "Non-finite"),
    ],
)
def test_public_projection_refuses_invalid_evidence(change, message):
    row = _record()
    row["metadata"]["ale_feedback"]["rounds"][1]["public"].update(change)
    with pytest.raises(ValueError, match=message):
        public_rounds(row, rounds=5)


def test_incomplete_public_feedback_is_not_private_failure():
    row = _record()
    feedback = row["metadata"]["ale_feedback"]
    feedback["rounds"].pop()
    with pytest.raises(RuntimeError, match="did not complete"):
        public_rounds(row, rounds=5)
    feedback["rounds"] = _record()["metadata"]["ale_feedback"]["rounds"]
    feedback["judge_error"] = {"evaluation_mode": "public"}
    with pytest.raises(RuntimeError, match="did not complete"):
        public_rounds(row, rounds=5)


def test_measurement_writes_private_audit_separately_and_checks_its_source(tmp_path, monkeypatch):
    diana_runner = pytest.importorskip("alphadiana.workflows.runner")
    monkeypatch.setattr(provenance, "verify_runtime", lambda: None)
    row = _record()
    lifecycle = []

    class MockRunner:
        result_store = SimpleNamespace(load=lambda: [row])

        def __init__(self, config):
            lifecycle.append("initialize")

        def setup(self):
            lifecycle.append("setup")

        def run(self):
            lifecycle.append("run")

        def teardown(self):
            lifecycle.append("teardown")

    monkeypatch.setattr(diana_runner, "Runner", MockRunner)
    config = SimpleNamespace(
        agent_name="pi",
        benchmark_name="ale_bench",
        ale_feedback={"rounds": 5},
        redo_all=False,
        num_samples=1,
        benchmark_config={"problem_ids": ["ahc008"]},
        output_dir=tmp_path / "verified",
    )
    audit_path = tmp_path / "protected" / "verified.json"
    public = measure_harness(config, audit_path=audit_path)
    assert public == public_rounds(_record(), rounds=5)
    assert lifecycle == ["initialize", "setup", "run", "teardown"]
    assert stat.S_IMODE(audit_path.stat().st_mode) == 0o600
    assert json.loads(audit_path.read_text()) == {
        "task_id": "ahc008",
        "selected_round": 2,
        "source_sha256": "2" * 64,
        "status": "completed",
        "aggregate": {
            "verdict": "ACCEPTED",
            "reported_cases": 100,
            "absolute_score": 812.5,
            "relative_score": 0.8,
            "performance": 777,
            "rank": 10,
        },
    }

    row["score_metadata"]["source_sha256"] = "1" * 64
    config.output_dir = tmp_path / "mismatch"
    audit_path = tmp_path / "protected" / "mismatch.json"
    assert measure_harness(config, audit_path=audit_path) == public
    assert json.loads(audit_path.read_text()) == {
        "task_id": "ahc008",
        "selected_round": 2,
        "source_sha256": "2" * 64,
        "status": "failed",
        "reason": "source_mismatch",
    }

    row.update(score=None, score_metadata={}, error={"unsafe_failure_text": "redact"})
    config.output_dir = tmp_path / "failed"
    audit_path = tmp_path / "protected" / "failed.json"
    assert measure_harness(config, audit_path=audit_path) == public
    assert json.loads(audit_path.read_text())["reason"] == "private_result_unavailable"
    assert "redact" not in audit_path.read_text()

    row.pop("error")
    row["score_metadata"] = ["not the expected private result"]
    config.output_dir = tmp_path / "invalid"
    audit_path = tmp_path / "protected" / "invalid.json"
    assert measure_harness(config, audit_path=audit_path) == public
    assert json.loads(audit_path.read_text())["reason"] == "invalid_private_result"

    row["metadata"]["ale_feedback"] = {
        "outcome": "no_submission",
        "rounds": [
            {"round": number, "finish_reason": "stop", "outcome": "no_submission"}
            for number in range(1, 6)
        ],
    }
    config.output_dir = tmp_path / "unsubmitted"
    audit_path = tmp_path / "protected" / "unsubmitted.json"
    assert measure_harness(config, audit_path=audit_path)["outcome"] == "no_submission"
    assert json.loads(audit_path.read_text()) == {
        "task_id": "ahc008",
        "selected_round": None,
        "source_sha256": None,
        "status": "not_applicable",
    }
