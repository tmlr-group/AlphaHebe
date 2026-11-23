"""Read-only recovery of matched GEPA evidence, without a model or judge."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.benchmarks.ale_gepa_recovery import load_gepa_recovery
from alphahebe.integrations.diana.benchmarks.ale_rounds import _private_audit, public_rounds


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def archive(tmp_path):
    previous = tmp_path / "run"
    task = SimpleNamespace(
        task_id="ale_bench_ahc008",
        problem="Public statement",
        metadata={
            "problem_id": "ahc008",
            "lite_version": False,
            "code_language": "cpp20",
            "judge_version": "202301",
            "ale_bench_version": "1.6.1",
            "score_type": "maximize",
            "public_seed_count": 50,
            "public_seeds_digest": "public-seed-fixture",
            "private_seeds_digest": "PRIVATE_SEED_DIGEST",
        },
    )
    identity = {
        "task": "ahc008",
        "recipe_sha256": sha("recipe"),
        "benchmark": {"lite_version": False},
        "scorer": {"evaluation_mode": "private", "submission_source": "workspace"},
        "ale_feedback": {"rounds": 5, "parallel_judges": 1},
        "runtime": {"mode": "verified", "package": "alphadiana", "commit": "fixture"},
        "solver": {
            "image": "fixture-image",
            "model": "fixture-model",
            "api_base": "http://10.0.2.2:20000/v1",
            "system_prompt": "Initial instruction",
        },
    }
    optimizer = {
        "gepa": {"commit": "fixture"},
        "reflection": {"endpoint_digest": sha("http://127.0.0.1:20000/v1"), "temperature": 1.0},
    }
    original = identity | {"baseline_recovery": {"reused_rounds": 4}}
    write(previous / "manifest.json", original | {"method": "gepa", "optimizer": optimizer})
    prompt = "First candidate with UTF-8: naïve strategy.\nA second instruction."
    base = {}
    candidate = {}
    for index, info in enumerate((base, candidate)):
        text = prompt if index else identity["solver"]["system_prompt"]
        version = {"system_prompt": text, "extension": None}
        key = digest({"measurement": original, "version": version})
        measurement = previous / f"measurement-{index:02d}"
        write(measurement / "harness.json", version | {"measurement_id": key})
        run_id = ("decaf", "c0ffee")[index]
        diana = measurement / "diana"
        lock = diana / ".run-leases" / f"{run_id}.lock"
        lock.parent.mkdir(parents=True)
        lock.touch()
        run = diana / run_id
        common = {
            "agent_name": "pi",
            "agent_version": "1.5.0",
            "benchmark_name": "ale_bench",
            "scorer_name": "ale_bench",
            "num_samples": 1,
            "run_id": run_id,
        }
        write(
            run / "run_manifest.json",
            common
            | {
                "expected_task_ids": [task.task_id],
                "task_metadata_by_id": {task.task_id: task.metadata},
                "agent_identity": {
                    "schema": "alphadiana.pi-settings.v2",
                    "settings": identity["solver"]
                    | {"system_prompt": text, "api_key": "PRIVATE_CREDENTIAL_PLACEHOLDER"},
                },
                "task_contract": {
                    "schema": "diana.task-contract.v1",
                    "benchmark": {
                        "name": "ale_bench",
                        "config": identity["benchmark"] | {"problem_ids": [identity["task"]]},
                    },
                    "scorer": {"name": "ale_bench", "config": identity["scorer"]},
                    "ale_feedback": identity["ale_feedback"]
                    | ({"resume_prefix": {"rounds": []}} if index == 0 else {}),
                },
            },
        )
        record = common | {
            "task_id": task.task_id,
            "problem": task.problem,
            "task_metadata": task.metadata,
            "sample_index": 0,
            "attempt_id": ("1" if index else "0") * 32,
            "ground_truth": "PRIVATE_GOLD",
            "score_status_source": "recorded",
            "metadata": {"runtime": "podman", "image": identity["solver"]["image"]},
        }
        info.update(
            path=measurement,
            record=diana / f"{run_id}.jsonl",
            run=run,
            workspace=run / "artifacts" / task.task_id / "workspace",
            value=record,
        )
        if index == 1:
            record.update(
                score_status="runtime_error",
                score=None,
                score_metadata={},
                error={"error_type": "native_harness_execution"},
            )
            record["metadata"]["ale_feedback"] = {"rounds": []}
            lifecycle = run / "lifecycle" / f"{task.task_id}.jsonl"
            lifecycle.parent.mkdir()
            events = [
                {"task_id": task.task_id, "sample_index": 0, "run_id": run_id, "stage": stage}
                for stage in ("selected", "launched", "task_json_written")
            ]
            lifecycle.write_text("\n".join(json.dumps(event) for event in events) + "\n")
            info["lifecycle"] = lifecycle
        else:
            source = "int main() {}"
            src_sha = sha(source)
            rounds = [
                {"round": number, "finish_reason": "stop", "outcome": "no_submission"}
                for number in range(1, 6)
            ]
            rounds[-1] = {
                "round": 5,
                "finish_reason": "stop",
                "source_sha256": src_sha,
                "native": {"text": "NATIVE_TRACE"},
                "public": {
                    "evaluation_mode": "public",
                    "source_sha256": src_sha,
                    "score_type": "maximize",
                    "public_seed_count": 50,
                    "reported_case_count": 50,
                    "allow_score_non_ac": False,
                    "absolute_score": 100.0,
                    "judge_result": "ACCEPTED",
                    "case_results": [{"verdict": "ACCEPTED"}] * 50,
                },
            }
            official = info["workspace"] / "round-5" / "solution.cpp"
            official.parent.mkdir(parents=True)
            official.write_text(source)
            (info["workspace"] / "solution.cpp").write_text(source)
            record["metadata"]["ale_feedback"] = {
                "rounds": rounds,
                "selected_round": 5,
                "outcome": "selected",
            }
            record.update(
                error=None,
                score_status="valid_scored",
                score=0.9,
                score_metadata={
                    "evaluation_mode": "private",
                    "submission_source": "workspace",
                    "submission_path": "solution.cpp",
                    "source_sha256": src_sha,
                    "absolute_score": 99.0,
                    "judge_result": "ACCEPTED",
                    "private_case_count": 1,
                    "reported_case_count": 1,
                    "case_results": [{"secret": "PRIVATE_CASE"}],
                },
            )
            public = public_rounds(record, rounds=5)
            write(
                measurement / "public.json",
                public | {"path": "measurement-00", "measurement_id": key},
            )
            write(
                measurement / "private-audit.json", _private_audit(record, public, task_id="ahc008")
            )
        write(info["record"], record)

    log = tmp_path / "outputs/optimize_anything/gepa-abc/gepa/date/gepa_state/run_log.txt"
    log.parent.mkdir(parents=True)
    log.write_text(
        "Iteration 0: Base program full valset score: 100.0 over 1 / 1 examples\n"
        "Iteration 1: Selected program 0 score: 100.0\n"
        f"Iteration 1: Proposed new text for current_candidate: {prompt}\n"
        "Iteration 1: Exception during optimization: "
        "Diana did not complete the public feedback loop\n"
        "Traceback (most recent call last):\n"
    )
    (log.parent / "gepa_state.bin").write_bytes(b"This file must not be parsed.")
    new_identity = deepcopy(identity)
    new_identity["solver"]["api_base"] = "http://10.0.2.2:20001/v1"
    new_optimizer = deepcopy(optimizer)
    new_optimizer["reflection"]["endpoint_digest"] = sha("http://127.0.0.1:20001/v1")
    return SimpleNamespace(
        old=original,
        previous=previous,
        identity=new_identity,
        optimizer=new_optimizer,
        task=task,
        baseline=base,
        candidate=candidate,
        log=log,
        prompt=prompt,
    )


def resume(archive, *, baseline_sha256=None, proposal_sha256=None):
    return load_gepa_recovery(
        archive.previous,
        identity=archive.identity,
        optimizer=archive.optimizer,
        task=archive.task,
        baseline_sha256=baseline_sha256
        or hashlib.sha256(archive.baseline["record"].read_bytes()).hexdigest(),
        proposal_sha256=proposal_sha256 or sha(archive.prompt),
    )


def test_recovers_public_baseline_and_exact_proposal_without_private_feedback(archive):
    files = (archive.baseline["record"], archive.candidate["record"], archive.log)
    prior = [p.read_bytes() for p in files]
    recovery = resume(archive)
    assert [p.read_bytes() for p in files] == prior
    assert recovery.proposal == archive.prompt
    assert recovery.public["search_reward"] == 100.0
    assert recovery.public["selected_round"] == 5
    assert "measurement_id" not in recovery.public and "path" not in recovery.public
    assert recovery.private_audit["aggregate"]["absolute_score"] == 99.0
    assert recovery.origin["reused_rounds"] == 5
    assert recovery.origin["proposal_ordinal"] == 1
    visible = json.dumps([recovery.public, recovery.origin])
    assert not any(label in visible for label in ("PRIVATE", "NATIVE_TRACE", "99.0"))
    assert "PRIVATE_CASE" not in json.dumps(recovery.private_audit)


@pytest.mark.parametrize(
    "change,match",
    [
        ("runtime", "changed runtime"),
        ("solver", "solver or reflection settings"),
        ("image", "solver or reflection settings"),
        ("endpoint", "same scoped local relay"),
        ("split", "Diana task or runtime"),
        ("candidate_source", "does not bind the same harness"),
        ("judged_candidate", "must not have"),
        ("candidate_lifecycle", "does not prove"),
        ("completed_inner_round", "before completing"),
        ("candidate_log", "the archived first"),
        ("public", "sealed Diana row"),
        ("private", "private audit differs"),
        ("source", "source does not match"),
        ("selected_source", "source does not match"),
        ("extra_slot", "unfinished GEPA"),
        ("symlink", "symlink"),
    ],
)
def test_rejects_unsafe_archive_evidence(archive, change, match):
    base, candidate = archive.baseline, archive.candidate
    if change == "runtime":
        archive.identity["runtime"]["commit"] = "changed"
    elif change in {"solver", "image"}:
        archive.identity["solver"]["model" if change == "solver" else "image"] = "changed"
    elif change == "endpoint":
        archive.optimizer["reflection"]["endpoint_digest"] = sha("http://elsewhere:20001/v1")
    elif change == "split":
        archive.task.metadata["private_seeds_digest"] = "changed"
    elif change == "candidate_source":
        manifest = candidate["run"] / "run_manifest.json"
        value = json.loads(manifest.read_text())
        value["agent_identity"]["settings"]["system_prompt"] = "rewritten"
        write(manifest, value)
    elif change == "judged_candidate":
        write(candidate["path"] / "public.json", {})
    elif change == "candidate_lifecycle":
        with candidate["lifecycle"].open("a") as handle:
            handle.write('{"stage":"scorer_started"}\n')
    elif change == "completed_inner_round":
        candidate["value"]["metadata"]["ale_feedback"]["rounds"] = [{"round": 1}]
        write(candidate["record"], candidate["value"])
    elif change == "candidate_log":
        archive.log.write_text(archive.log.read_text().replace("Iteration 1:", "Iteration 2:"))
    elif change == "public":
        value = json.loads((base["path"] / "public.json").read_text())
        write(base["path"] / "public.json", value | {"search_reward": 777.0})
    elif change == "private":
        value = json.loads((base["path"] / "private-audit.json").read_text())
        value["aggregate"]["absolute_score"] = 777.0
        write(base["path"] / "private-audit.json", value)
    elif change == "source":
        (base["workspace"] / "round-5" / "solution.cpp").write_text("changed")
    elif change == "selected_source":
        (base["workspace"] / "solution.cpp").write_text("changed")
    elif change == "extra_slot":
        (archive.previous / "measurement-02").mkdir()
    else:
        link = base["path"] / "public.json"
        target = link.with_name("elsewhere.json")
        link.rename(target)
        link.symlink_to(target)
    with pytest.raises(ValueError, match=match):
        resume(archive)


def test_recovery_requires_supplied_authoritative_hashes(archive):
    with pytest.raises(ValueError, match="Original Diana receipt"):
        resume(archive, baseline_sha256="0" * 64)
    with pytest.raises(ValueError, match="canonical prompt"):
        resume(archive, proposal_sha256="1" * 64)
