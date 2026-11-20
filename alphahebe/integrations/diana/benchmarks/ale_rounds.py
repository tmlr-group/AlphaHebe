"""Project Diana's revision history into a public-only, per-harness search result."""

import hashlib
import json
import math
import re
from pathlib import Path


def public_rounds(row, count):
    report = row["metadata"].get("ale_feedback", {})
    history = report.get("rounds", [])
    if [entry["round"] for entry in history] != list(range(1, count + 1)):
        raise RuntimeError("Diana did not complete all public solver rounds")
    rounds = []
    best = None
    best_reward = None
    for entry in history:
        item = {"round": entry["round"], "finish_reason": entry["finish_reason"]}
        budgets = entry.get("native", {}).get("runtime_budgets")
        item["model_calls"] = len(budgets) if isinstance(budgets, list) else None
        usage = entry.get("token_usage", {})
        item["token_usage"] = {k: v for k, v in usage.items() if type(v) is int}
        public = entry.get("public")
        if public is None:
            if entry.get("outcome") != "no_submission":
                raise RuntimeError("Missing public judge result")
            item["outcome"] = "no_submission"
        else:
            sha = entry["source_sha256"]
            if (
                public["evaluation_mode"] != "public"
                or public["source_sha256"] != sha
                or not re.fullmatch(r"[0-9a-f]{64}", sha)
                or public["public_seed_count"] != 50
                or len(public["case_results"]) != 50
            ):
                raise ValueError("Invalid public source or case inventory")
            raw = public["absolute_score"]
            direction = row["task_metadata"]["score_type"]
            if direction not in {"maximize", "minimize"} or public["score_type"] != direction:
                raise ValueError("Inconsistent ALE score direction")
            verdict = public["judge_result"]
            eligible = (verdict == "ACCEPTED" or public["allow_score_non_ac"]) and any(
                case["verdict"] == "ACCEPTED" for case in public["case_results"]
            )
            item.update(
                source_sha256=sha,
                judge_result=verdict,
                absolute_score=raw,
                outcome="eligible" if eligible else "ineligible",
            )
            if eligible:
                if type(raw) not in (int, float) or not math.isfinite(raw):
                    raise ValueError("Invalid eligible public score")
                reward = raw if direction == "maximize" else -raw
                if best is None or reward > best_reward:
                    best, best_reward = item, reward
        rounds.append(item)
    selected = best["round"] if best else None
    if selected != report.get("selected_round"):
        raise ValueError("Diana and Hebe selected different public rounds")
    private = row.get("score_metadata", {})
    if best and not row.get("error"):
        if (
            private.get("evaluation_mode") != "private"
            or private.get("source_sha256") != best["source_sha256"]
        ):
            raise ValueError("Private judge source differs from public selection")
    if best is None and report.get("outcome") not in {
        "no_eligible_public_candidate",
        "no_submission",
    }:
        raise RuntimeError("Public evaluation did not reach a final outcome")
    return {
        "task_id": row["task_id"],
        "sample_index": row["sample_index"],
        "rounds": rounds,
        "selected_round": selected,
        "score": best_reward,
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
