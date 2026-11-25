"""Project completed Diana ALE feedback without exposing private scores to search."""

import hashlib
import json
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


def revision_record(row, count):
    projection = public_rounds(row, rounds=count)
    selected = projection["selected_round"]
    entries = projection["rounds"]
    for entry, event in zip(entries, row["metadata"]["ale_feedback"]["rounds"], strict=True):
        budgets = event.get("native", {}).get("runtime_budgets")
        entry["model_calls"] = len(budgets) if isinstance(budgets, list) else None
        entry["token_usage"] = {
            k: v for k, v in event.get("token_usage", {}).items() if type(v) is int
        }
        if "public" in event:
            public = event["public"]
            if public["score_type"] != row["task_metadata"]["score_type"]:
                raise ValueError("Inconsistent ALE score direction")
            entry["judge_result"] = entry.pop("verdict")
            entry["absolute_score"] = entry.pop("raw_score")
            eligible = entry["accepted_cases"] > 0 and (
                entry["judge_result"] == "ACCEPTED" or public["allow_score_non_ac"]
            )
            entry["outcome"] = "eligible" if eligible else "ineligible"
    best = entries[selected - 1] if selected is not None else None
    if best and not row.get("error"):
        private = row.get("score_metadata", {})
        if (
            private.get("evaluation_mode") != "private"
            or private.get("source_sha256") != best["source_sha256"]
        ):
            raise ValueError("Private judge source differs from public selection")
    return {
        "task_id": row["task_id"],
        "sample_index": row["sample_index"],
        "rounds": entries,
        "selected_round": selected,
        "score": projection["search_reward"],
        "correct": bool(best and best["judge_result"] == "ACCEPTED"),
    }


def revision_report(observations, evidence, directory, selected_label):
    """Join frozen public decisions to their records, then summarize protected outcomes."""
    directory = Path(directory)
    runs = {}
    for trial_id, receipt in evidence.items():
        label = trial_id.split("-", 2)[-1]
        refs = [r[8:] for r in receipt.trajectory_refs if r.startswith("diana://")]
        if not refs and receipt.error:
            refs = re.findall(r"private run ([a-f0-9]{32})\b", receipt.error)
        if len(refs) == 1:
            runs[label] = directory / "search" / refs[0]
    rows = []
    best_raw = best_reward = None
    private = {}
    for observation in observations:
        label = observation["candidate"]
        row = {
            k: observation[k]
            for k in (
                "candidate",
                "parent",
                "status",
                "artifact_digest",
                "trial_id",
                "rejection_reason",
            )
            if k in observation
        }
        if observation["status"] == "no_submission":
            row["reason"] = observation.get("feedback", {}).get("reason")
        if observation["status"] == "proposal_failed":
            row["reason"] = observation.get("feedback", {}).get("kind")
        folder = runs.get(label)
        if folder and (folder / "result.json").is_file():
            (public,) = json.loads((folder / "result.json").read_text())["records"]
            number = public["selected_round"]
            raw = public["rounds"][number - 1]["absolute_score"] if number is not None else None
            reward = public["score"]
            row.update(
                rounds=public["rounds"],
                selected_round=number,
                absolute_score=raw,
                search_reward=reward,
                execution=folder.name,
            )
            if reward is not None and (best_reward is None or reward > best_reward):
                best_reward, best_raw = reward, raw
            if label in {"baseline", selected_label} and number is not None:
                path = folder / "traces" / (folder.name + ".jsonl")
                (native,) = [json.loads(line) for line in path.read_text().splitlines() if line]
                sha = public["rounds"][number - 1]["source_sha256"]
                if native.get("error"):
                    private[label] = {"status": "failed", "selected_source_sha256": sha}
                else:
                    meta = native["score_metadata"]
                    if meta["source_sha256"] != sha or meta["evaluation_mode"] != "private":
                        raise ValueError("Frozen public selection and private result disagree")
                    private[label] = {
                        "status": "complete",
                        **{
                            k: meta[k]
                            for k in (
                                "source_sha256",
                                "absolute_score",
                                "judge_result",
                                "private_case_count",
                                "rank",
                                "performance",
                            )
                        },
                    }
        entry = directory / "proposer" / label
        submitted = entry / "proposal.json"
        if submitted.exists():
            proposal = json.loads(submitted.read_text())
            request = json.loads((entry / "request.json").read_text())
            (filename,) = proposal["files"]
            parent = request["population"][proposal["parent"]][filename]
            before = hashlib.sha256(parent.encode()).hexdigest()
            after = hashlib.sha256(proposal["files"][filename].encode()).hexdigest()
            effect_path = directory / "search" / f"effect-{before}-{after}.json"
            row.update(parent_source_sha256=before, candidate_source_sha256=after)
            if effect_path.exists():
                row["effect_check"] = json.loads(effect_path.read_text())
        checkpoint = entry / "checkpoint.json"
        if checkpoint.exists():
            from alphahebe.integrations.pi.checkpoint import checkpoint_usage

            data = json.loads(checkpoint.read_text())
            row["proposer_usage"] = checkpoint_usage(
                data["messages"], {"reported_cost": None}, data.get("pi_entries", [])
            )
            row["proposer_usage"]["provider_dispatches"] = data["provider_dispatches"]
        row["best_public_absolute_score"] = best_raw
        rows.append(row)
    write_json(directory / "private-aggregates.json", private)
    return rows
