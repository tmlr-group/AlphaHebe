import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.text_opt_methods.harness_optimization.ale.recovery import load_baseline_recovery


@pytest.fixture
def interrupted(tmp_path):
    diana = tmp_path / "measurement-00" / "diana"
    run = "decaf"
    task = SimpleNamespace(
        task_id="ale_bench_ahc008",
        problem="original public problem",
        metadata={
            "problem_id": "ahc008",
            "lite_version": False,
            "public_seed_count": 50,
            "public_seeds_digest": "seeds",
            "private_seeds_digest": "protected seed digest",
        },
    )
    solver = {"image": "old-image", "api_base": "http://old", "system_prompt": "Solve", "seed": 0}
    old = {
        "task": "ahc008",
        "recipe_sha256": "recipe",
        "benchmark": {"lite_version": False},
        "scorer": {"evaluation_mode": "private"},
        "ale_feedback": {"rounds": 5, "parallel_judges": 1},
        "runtime": {"package": "alphadiana", "mode": "verified", "commit": "earlier-provider"},
        "method": "gepa",
        "solver": solver,
    }
    lock = diana / ".run-leases" / f"{run}.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()
    (tmp_path / "manifest.json").write_text(json.dumps(old))
    (diana.parent / "harness.json").write_text(
        json.dumps({"system_prompt": "Solve", "extension": None})
    )
    rounds = [
        {"round": idx, "finish_reason": "stop", "wall_time_sec": 12, "token_usage": {}}
        for idx in range(1, 5)
    ]
    rounds[0]["outcome"] = "no_submission"
    sources = {}
    for idx, entry in enumerate(rounds[1:], 2):
        source = f"// round {idx}\nint main() {{}}\n"
        path = (
            diana / run / "artifacts" / task.task_id / "workspace" / f"round-{idx}" / "solution.cpp"
        )
        path.parent.mkdir(parents=True)
        path.write_text(source)
        sources[idx] = path
        sha = hashlib.sha256(source.encode()).hexdigest()
        entry["source_sha256"] = sha
        entry["native"] = {"reasoning": "do not import native"}
        entry["public"] = {
            "source_sha256": sha,
            "evaluation_mode": "public",
            "absolute_score": idx * 50,
            "judge_result": "ACCEPTED",
            "allow_score_non_ac": False,
            "score_type": "maximize",
            "public_seed_count": 50,
            "reported_case_count": 50,
            "case_results": [{"verdict": "ACCEPTED", "absolute_score": idx, "message": "ok"}] * 50,
        }
    row = {
        "task_id": task.task_id,
        "problem": task.problem,
        "task_metadata": task.metadata,
        "run_id": run,
        "attempt_id": "earlier-attempt",
        "agent_name": "pi",
        "sample_index": 0,
        "num_samples": 1,
        "score": None,
        "error": {"error_type": "native_harness_tokenize"},
        "metadata": {"image": solver["image"], "ale_feedback": {"rounds": rounds}},
    }
    record = diana / f"{run}.jsonl"
    record.write_text(json.dumps(row) + "\n")
    identity = old | {"solver": solver | {"image": "new-image", "api_base": "http://new"}}
    return SimpleNamespace(
        output=tmp_path,
        identity=identity,
        task=task,
        record=record,
        lock=lock,
        sources=sources,
    )


def recover(fixture, digest=None):
    return load_baseline_recovery(
        fixture.output,
        identity=fixture.identity,
        method="gepa",
        task=fixture.task,
        receipt_sha256=digest or hashlib.sha256(fixture.record.read_bytes()).hexdigest(),
    )


def test_recover_four_official_rounds_does_not_copy_private_or_native(interrupted):
    interrupted.identity["experiment_source_sha256"] = "a" * 64
    previous_bytes = interrupted.record.read_bytes()
    finished = recover(interrupted)
    assert finished.origin["starts_at_round"] == 5
    assert finished.origin["reused_rounds"] == 4
    assert finished.origin["prior_solver_image"] == "old-image"
    assert finished.prefix["rounds"][0]["outcome"] == "no_submission"
    assert finished.prefix["sources"]["4"] == interrupted.sources[4].read_text()
    assert "protected seed digest" not in json.dumps(finished.prefix)
    assert "do not import native" not in json.dumps(finished.prefix)
    assert interrupted.record.read_bytes() == previous_bytes


@pytest.mark.parametrize(
    "field", ["receipt", "source", "task", "solver", "private", "active", "summary", "example"]
)
def test_recovery_rejects_unbound_or_active_evidence(interrupted, field):
    if field == "receipt":
        with pytest.raises(ValueError, match="SHA-256"):
            recover(interrupted, "0" * 64)
        return
    if field == "active":
        with interrupted.lock.open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(RuntimeError, match="still active"):
                recover(interrupted)
        return
    if field == "source":
        interrupted.sources[4].write_text("wrong source")
    elif field == "task":
        interrupted.task.problem = "changed"
    elif field == "solver":
        interrupted.identity["solver"]["seed"] = 1
    elif field == "example":
        manifest_path = interrupted.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) | {"experiment_source_sha256": "a" * 64}
        manifest_path.write_text(json.dumps(manifest))
        interrupted.identity["experiment_source_sha256"] = "b" * 64
    elif field == "private":
        row = json.loads(interrupted.record.read_text())
        row["metadata"]["ale_feedback"]["rounds"][-1]["public"]["evaluation_mode"] = "private"
        interrupted.record.write_text(json.dumps(row))
    else:
        Path(interrupted.output, "summary.json").touch()
    with pytest.raises(ValueError):
        recover(interrupted)
