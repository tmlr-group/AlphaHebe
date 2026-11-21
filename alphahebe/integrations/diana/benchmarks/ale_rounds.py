"""Project completed Diana public-feedback rounds for a Meta-Harness search."""

import math
import re


def public_rounds(record, *, rounds):
    """Read only the five-round public transcript, including on a private judge failure."""
    report = record.get("metadata", {}).get("ale_feedback", {})
    history = report.get("rounds", [])
    if len(history) != rounds or report.get("outcome") not in {
        "selected",
        "no_submission",
        "no_eligible_public_candidate",
    }:
        raise RuntimeError("Diana did not complete the public feedback loop")
    entries = []
    selected = None
    best_reward = None
    for number, event in enumerate(history, 1):
        if event.get("round") != number:
            raise ValueError("Unexpected public round identity")
        entry = {"round": number, "finish_reason": event["finish_reason"]}
        if event.get("outcome") == "no_submission":
            entry["outcome"] = "no_submission"
        else:
            result = event["public"]
            if (
                result["evaluation_mode"] != "public"
                or result["public_seed_count"] != 50
                or len(result["case_results"]) != 50
                or result["score_type"] not in {"minimize", "maximize"}
                or not re.fullmatch("[a-f0-9]{64}", event["source_sha256"])
                or result["source_sha256"] != event["source_sha256"]
            ):
                raise ValueError("Invalid public ALE judge evidence")
            raw = result["absolute_score"]
            if type(raw) not in (int, float) or not math.isfinite(raw):
                raise ValueError("Non-finite public ALE score")
            cases = [case["verdict"] for case in result["case_results"]]
            entry.update(
                source_sha256=event["source_sha256"],
                raw_score=raw,
                verdict=result["judge_result"],
                accepted_cases=cases.count("ACCEPTED"),
            )
            if "ACCEPTED" in cases and (
                entry["verdict"] == "ACCEPTED" or result["allow_score_non_ac"]
            ):
                reward = raw if result["score_type"] == "maximize" else -raw
                if best_reward is None or reward > best_reward:
                    selected, best_reward = number, reward
        entries.append(entry)
    if selected != report.get("selected_round") or (selected is not None) != (
        report["outcome"] == "selected"
    ):
        raise ValueError("Diana selection disagrees with the public evidence")
    return {"rounds": entries, "selected_round": selected, "search_reward": best_reward}


def measure_harness(config):
    """Run one fresh native Pi harness. Diana retains the protected records on disk."""
    from pathlib import Path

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
        return public_rounds(row, rounds=config.ale_feedback["rounds"])
    finally:
        runner.teardown()
