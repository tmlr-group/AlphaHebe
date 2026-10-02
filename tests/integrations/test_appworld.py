"""Runtime-neutral AppWorld projections and the extracted protocol contracts."""

import json
from pathlib import Path

import pytest

from alphahebe.integrations.appworld import aggregate_successes, official_result, public_feedback
from examples.appworld import analyze_results
from examples.appworld import gepa_combee_protocol as protocol


def metadata(split="train", success=True):
    return {
        "split": split,
        "official_evaluation": {
            "success": success,
            "pass_count": 1,
            "fail_count": 1,
            "failures": [{"requirement": "finish", "trace": "PRIVATE"}],
            "ground_truth": "PRIVATE",
        },
    }


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_success_is_not_coerced(value):
    with pytest.raises(ValueError, match="boolean"):
        official_result(metadata(success=value))


@pytest.mark.parametrize("authority,split", [("promotion", "dev"), ("search", "test_normal")])
def test_protected_feedback_is_rejected(authority, split):
    with pytest.raises(ValueError, match="authorized"):
        public_feedback(metadata(split), authority=authority)


def test_public_feedback_whitelist_and_bound():
    score, feedback = public_feedback(metadata(), authority="search")
    assert score == 1.0 and "finish" in feedback and "PRIVATE" not in feedback
    value = metadata()
    value["execution_error"] = "x" * 10000
    assert len(public_feedback(value, authority="search")[1]) == 4096


def test_aggregation_preserves_official_task_and_scenario_rates():
    rows = [
        {"task_id": "a_1", "success": True},
        {"task_id": "a_2", "success": False},
        {"task_id": "b_1", "success": True},
    ]
    result = aggregate_successes(rows)
    assert result["task_goal_completion"] == 66.7
    assert result["scenario_goal_completion"] == 50.0


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"task_id": "a_1", "success": "false"}],
        [{"task_id": "a_1", "success": False, "environment_failure": True}],
        [{"task_id": "a_1", "success": True}] * 2,
    ],
)
def test_invalid_or_unmeasured_aggregation_fails(rows):
    with pytest.raises(ValueError):
        aggregate_successes(rows)


def prepare_data(root: Path):
    root.mkdir()
    manifest = {"appworld_version": "0.2.0.dev0", "splits": {}}
    for split, count in [("train", 90), ("dev", 2), ("test_normal", 3)]:
        path = root / f"{split}.jsonl"
        path.write_text(
            "\n".join(
                json.dumps(
                    {
                        "task_id": f"{split}_{i}",
                        "question": f"{split} public {i}",
                        "split": split,
                    }
                )
                for i in range(count)
            )
            + "\n"
        )
        manifest["splits"][split] = {"count": count, "file_sha256": protocol.sha256_file(path)}
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_matched_plan_is_explicitly_not_a_runtime(tmp_path):
    data = tmp_path / "data"
    prepare_data(data)
    manifest = protocol.generate(tmp_path / "plan", data_dir=data)
    arms = protocol.read_arms(manifest)
    assert len(arms) == 8
    for arm in arms:
        plan = json.loads(arm.config.read_text())
        assert plan["status"] == "requires_diana_appworld_adapter"
        assert plan["reflection_call_cap"] == (140 if arm.method == "combee" else 20)
        assert "run" not in plan and "alphaapollo" not in arm.config.read_text()
    summary = json.loads((manifest.parent / "protocol.json").read_text())
    assert summary["appworld_version"] == "0.2.0.dev0"
    for name, checksum in summary["config_checksums"].items():
        assert protocol.sha256_file(manifest.parent / name) == checksum
    with pytest.raises(ValueError, match="empty"):
        protocol.generate(manifest.parent, data_dir=data)


def test_changed_data_is_refused_before_plan_creation(tmp_path):
    data = tmp_path / "data"
    prepare_data(data)
    (data / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        protocol.generate(tmp_path / "plan", data_dir=data)
    assert not (tmp_path / "plan").exists()


def test_analysis_retains_incomplete_status(tmp_path):
    data = tmp_path / "data"
    prepare_data(data)
    manifest = protocol.generate(tmp_path / "plan", data_dir=data)
    result, _csv, _markdown = analyze_results.analyze(manifest, output=tmp_path / "report")
    report = json.loads(result.read_text())
    assert report["paired_bootstrap"]["conclusion"] == "incomplete"
    assert report["complete"] is False
