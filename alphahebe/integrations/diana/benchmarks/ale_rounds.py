"""Project completed Diana ALE feedback without exposing private scores to search."""

import math
import re
from collections import Counter
from pathlib import Path

from alphahebe._internal.json_file import write_json

_PUBLIC_CASES = 50
_DIRECTIONS = {"minimize", "maximize"}
_FINISH_REASONS = {"stop", "completed", "length"}
_COMPLETED_OUTCOMES = {"selected", "no_submission", "no_eligible_public_candidate"}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _verdict(value):
    return isinstance(value, str) and re.fullmatch("[A-Z][A-Z_]*", value) is not None


def _public_costs(event):
    usage = event.get("token_usage", {})
    costs = {}
    if isinstance(usage, dict):
        costs["token_usage"] = {
            key: usage[key]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if key in usage and type(usage[key]) is int and usage[key] >= 0
        }
    time = event.get("wall_time_sec")
    if _finite(time) and time >= 0:
        costs["wall_time_sec"] = time
    # Each row records a prepared request, not proof of provider completion.
    native = event.get("native")
    requests = native.get("runtime_budgets") if isinstance(native, dict) else None
    if isinstance(requests, list):
        costs["provider_requests_prepared"] = {
            kind: sum(isinstance(row, dict) and row.get("kind") == kind for row in requests)
            for kind in ("generation", "compaction")
        }
    return costs


def _judged_round(event):
    result = event.get("public", {})
    case_rows = result.get("case_results", [])
    digest = event.get("source_sha256")
    verdict = result.get("judge_result")
    direction = result.get("score_type")
    cases = [case.get("verdict") for case in case_rows if isinstance(case, dict)]
    if (
        result.get("evaluation_mode") != "public"
        or result.get("public_seed_count") != _PUBLIC_CASES
        or result.get("reported_case_count", len(case_rows)) != _PUBLIC_CASES
        or len(case_rows) != _PUBLIC_CASES
        or len(cases) != _PUBLIC_CASES
        or direction not in _DIRECTIONS
        or not isinstance(digest, str)
        or re.fullmatch("[a-f0-9]{64}", digest) is None
        or result.get("source_sha256") != digest
        or not _verdict(verdict)
        or verdict == "INTERNAL_ERROR"
        or any(not _verdict(case) or case == "INTERNAL_ERROR" for case in cases)
        or (verdict == "ACCEPTED") != all(case == "ACCEPTED" for case in cases)
        or type(result.get("allow_score_non_ac")) is not bool
    ):
        raise ValueError("Invalid public ALE judge evidence")
    raw = result.get("absolute_score")
    if not _finite(raw):
        raise ValueError("Non-finite public ALE score")
    counts = dict(Counter(cases))
    accepted = counts.get("ACCEPTED", 0)
    score = None
    if accepted and (verdict == "ACCEPTED" or result["allow_score_non_ac"]):
        score = raw if direction == "maximize" else -raw
    return (
        {
            "outcome": "eligible" if score is not None else "ineligible",
            "source_sha256": digest,
            "raw_score": raw,
            "verdict": verdict,
            "accepted_cases": accepted,
            "reported_cases": len(case_rows),
            "verdict_counts": counts,
        },
        direction,
        score,
    )


def public_rounds(record, *, rounds):
    """Read a completed public transcript, including after a private judge failure."""
    report = record.get("metadata", {}).get("ale_feedback", {})
    history = report.get("rounds", [])
    if (
        type(rounds) is not int
        or rounds < 1
        or not isinstance(history, list)
        or len(history) != rounds
        or report.get("outcome") not in _COMPLETED_OUTCOMES
        or report.get("judge_error", {}).get("evaluation_mode") == "public"
    ):
        raise RuntimeError("Diana did not complete the public feedback loop")
    entries = []
    selected = None
    best_reward = None
    direction = record.get("task_metadata", {}).get("score_type")
    if direction is not None and direction not in _DIRECTIONS:
        raise ValueError("Invalid ALE task score direction")
    judged_count = 0
    for number, event in enumerate(history, 1):
        if type(event.get("round")) is not int or event["round"] != number:
            raise ValueError("Unexpected public round identity")
        finish = event.get("finish_reason")
        if finish not in _FINISH_REASONS:
            raise ValueError("Invalid public ALE round completion")
        entry = {"round": number, "finish_reason": finish, **_public_costs(event)}
        if event.get("outcome") == "no_submission":
            if "public" in event or "source_sha256" in event:
                raise ValueError("Unsubmitted ALE round includes judge or source evidence")
            entry["outcome"] = "no_submission"
        elif "outcome" not in event:
            judged, round_direction, reward = _judged_round(event)
            if direction is not None and direction != round_direction:
                raise ValueError("ALE score direction changed across public rounds")
            direction = round_direction
            judged_count += 1
            entry.update(judged)
            if reward is not None and (best_reward is None or reward > best_reward):
                selected, best_reward = number, reward
        else:
            raise ValueError("Invalid public ALE round outcome")
        entries.append(entry)
    outcome = (
        "eligible"
        if selected is not None
        else ("no_eligible_public_candidate" if judged_count else "no_submission")
    )
    expected_outcome = "selected" if outcome == "eligible" else outcome
    claimed = report.get("selected_round")
    if (
        selected != claimed
        or (claimed is not None and type(claimed) is not int)
        or report["outcome"] != expected_outcome
    ):
        raise ValueError("Diana selection disagrees with the public evidence")
    return {
        "rounds": entries,
        "selected_round": selected,
        "search_reward": best_reward,
        "outcome": outcome,
        "direction": direction,
    }


def _private_audit(record, public, *, task_id):
    selected = public["selected_round"]
    digest = public["rounds"][selected - 1]["source_sha256"] if selected else None
    audit = {"task_id": task_id, "selected_round": selected, "source_sha256": digest}
    if selected is None:
        return {**audit, "status": "not_applicable"}
    scored = record.get("score_metadata", {})
    if record.get("error") or not scored:
        return {**audit, "status": "failed", "reason": "private_result_unavailable"}
    if not isinstance(scored, dict):
        return {**audit, "status": "failed", "reason": "invalid_private_result"}
    if scored.get("source_sha256") != digest:
        return {**audit, "status": "failed", "reason": "source_mismatch"}
    verdict = scored.get("judge_result")
    count = scored.get("private_case_count")
    if (
        scored.get("evaluation_mode") != "private"
        or scored.get("submission_source") != "workspace"
        or not _verdict(verdict)
        or verdict == "INTERNAL_ERROR"
        or not _finite(scored.get("absolute_score"))
        or type(count) is not int
        or count < 1
        or scored.get("reported_case_count") != count
    ):
        return {**audit, "status": "failed", "reason": "invalid_private_result"}
    aggregate = {"verdict": verdict, "reported_cases": count}
    aggregate.update(
        (name, scored[name])
        for name in ("absolute_score", "relative_score", "performance", "rank")
        if _finite(scored.get(name))
    )
    return {**audit, "status": "completed", "aggregate": aggregate}


def measure_harness(config, *, audit_path: Path | None = None):
    """Run fresh native Pi; return only public evidence, optionally write a private audit."""

    from alphahebe.integrations.diana.provenance import verify_runtime

    verify_runtime()
    from alphadiana.workflows.runner import Runner

    if (
        config.agent_name != "pi"
        or config.benchmark_name != "ale_bench"
        or config.ale_feedback is None
        or config.redo_all
        or config.num_samples != 1
        or len(config.benchmark_config.get("problem_ids", [])) != 1
    ):
        raise ValueError("Expected one fresh native Pi ALE feedback run for one task")
    destination = Path(config.output_dir)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    runner = Runner(config)
    try:
        runner.setup()
        runner.run()
        (row,) = runner.result_store.load()
        task_id = config.benchmark_config["problem_ids"][0]
        if row["task_id"] != f"ale_bench_{task_id}" or row["sample_index"] != 0:
            raise ValueError("Unexpected Diana task or sample")
        public = public_rounds(row, rounds=config.ale_feedback["rounds"])
        if audit_path is not None:
            write_json(audit_path, _private_audit(row, public, task_id=task_id))
        return public
    finally:
        runner.teardown()
