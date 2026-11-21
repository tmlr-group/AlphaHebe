"""Project completed Diana public-feedback rounds for a Meta-Harness search."""

import hashlib
import json
import math
import re
from pathlib import Path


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
        if private.get("evaluation_mode") != "private" or private.get("source_sha256") != best["source_sha256"]:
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
    from alphahebe._internal.json_file import write_json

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
