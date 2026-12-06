"""Adapt ALE-Bench source submissions and public optimizer feedback."""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.optimization.search_feedback import TrainingFeedback
from alphahebe.optimization.evidence.search import SearchNoSubmission

_SOURCE_FILE = "solution.cpp"


def _workspace_settings(configuration, *, agent_name, agent_config):
    if (
        agent_name != "pi"
        or configuration.get("benchmark_name") != "ale_bench"
        or configuration.get("scorer_name") != "ale_bench"
        or configuration.get("ale_feedback") is not None
    ):
        return None
    settings = configuration.get("scorer_config", {})
    captures_file = "workspace_output_file" in agent_config
    if not isinstance(settings, Mapping):
        if captures_file:
            raise ValueError("ALE-Bench requires a mapping scorer_config")
        return None
    source = settings.get("submission_source")
    # Diana's initial file-capable scorer also treated per-case reporting as
    # an implicit workspace source. Do not allow that default without capture.
    scores_file = source == "workspace" or (
        "submission_source" not in settings and settings.get("record_case_results") is True
    )
    if not captures_file and not scores_file:
        return None
    if agent_config.get("workspace_output_file") != _SOURCE_FILE:
        raise ValueError(
            f"Standalone Pi ALE workspace judging requires workspace_output_file: {_SOURCE_FILE}"
        )
    if "submission_source" in settings and source != "workspace":
        raise ValueError(
            f"Pi workspace_output_file: {_SOURCE_FILE} requires "
            "ALE scorer_config.submission_source: workspace"
        )
    if settings.get("execution_profile", "docker") != "docker":
        raise ValueError("ALE workspace submission requires the Docker judge profile")
    return settings


def bind_pi_ale_workspace(
    configuration: Mapping[str, Any], *, agent_name: str, agent_config: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Bind the submission source before constructing an evaluation identity."""
    settings = _workspace_settings(configuration, agent_name=agent_name, agent_config=agent_config)
    if settings is None or "submission_source" in settings:
        return configuration
    return {**configuration, "scorer_config": {**settings, "submission_source": "workspace"}}


def require_bound_pi_ale_workspace(configuration: Mapping[str, Any], agent: Mapping) -> bool:
    """Check frozen inputs without changing their evaluator digest."""
    settings = _workspace_settings(
        configuration, agent_name=agent["name"], agent_config=agent["config"]
    )
    if settings is None:
        return False
    if "submission_source" not in settings:
        raise ValueError(
            "Set ALE scorer_config.submission_source: workspace before constructing "
            "the evaluation envelope for Pi workspace_output_file"
        )
    return True


class PiALEMetaHarnessFeedback(TrainingFeedback):
    """Exclude verified Pi turn-cap misses from public ALE search scores."""

    def _result(self, feedback):
        evidence = self.collector.evidence.get(feedback.candidate_id)
        if evidence is None:
            raise ValueError("Diana feedback has no recorded evidence")
        if getattr(evidence, "status", None) == "failed":
            # A candidate can fail after its source has been materialized (for
            # example, when the extension calls an unsupported Pi API). This
            # is an unscored submission, not a fatal search failure. Keep the
            # durable failed execution and let Meta-Harness continue.
            error = str(getattr(evidence, "error", "") or "")
            match = re.search(r"execution failed \(([^)]+)\)", error)
            failure_type = match.group(1) if match else "candidate_execution_failed"
            try:
                execution_id = self.collector.execution_id_for(feedback.candidate_id)
            except (AttributeError, ValueError):
                execution_id = "unavailable"
            raise SearchNoSubmission(
                f"Diana candidate execution failed ({failure_type}); "
                f"execution={execution_id}; no official score"
            )
        result = super()._result(feedback)
        cap = self.executor.agent["config"].get("max_turns")
        rows = result["records"]
        if (
            type(cap) is int
            and cap > 0
            and rows
            and all(
                row.get("finish_reason") == "length"
                and row.get("predicted") in (None, "")
                and "error" in row
                and row["error"] is None
                and row.get("score_status") == "valid_scored"
                and row.get("score_metadata") == {}
                and sum(step.get("role") == "assistant" for step in row["trajectory"]) == cap
                for row in rows
            )
        ):
            raise SearchNoSubmission(
                f"Pi exhausted its {cap}-call limit without final source. "
                "No official score; deliver runnable source before the limit."
            )
        return result


class PublicALEPromptFeedback(TrainingFeedback):
    """Project bounded public ALE outcome fields alongside prompt-search traces."""

    def __init__(self, collector, executor):
        super().__init__(collector, executor)
        configuration = executor.envelope.configuration
        if (
            configuration["benchmark_name"] != "ale_bench"
            or configuration["scorer_name"] != "ale_bench"
            or configuration.get("scorer_config", {}).get("evaluation_mode") != "public"
        ):
            raise ValueError("ALE training feedback requires official public evaluation")

    def _project(self, result):
        projected = super()._project(result)
        verdicts = []
        for row in result["records"][:4]:
            metadata = row.get("score_metadata") or {}
            if metadata and metadata.get("evaluation_mode") != "public":
                raise ValueError("Non-public ALE verdict reached optimizer feedback")
            verdicts.append(
                {
                    "task_id": row["task_id"],
                    "sample_index": row.get("sample_index"),
                    "judge_result": metadata.get("judge_result"),
                    "absolute_score": metadata.get("absolute_score"),
                }
            )
        projected["outcome_summary"] = {
            "metric": (
                "Official public absolute score; use the original task's scoring direction "
                "and the maximized normalized fitness"
            ),
            "verdicts": verdicts,
        }
        return projected


class ALEBenchTrainingFeedback(TrainingFeedback):
    """Expose only official public verdicts to a source-optimization session."""

    def __init__(self, collector, executor):
        super().__init__(collector, executor)
        configuration = executor.envelope.configuration
        if (
            configuration["benchmark_name"] != "ale_bench"
            or configuration["scorer_name"] != "ale_bench"
            or configuration.get("scorer_config", {}).get("evaluation_mode") != "public"
        ):
            raise ValueError("ALE training feedback requires official public evaluation")

    @property
    def identity(self):
        return {
            "schema": "alphahebe.ale-training-feedback.v1",
            "authority": "search",
            "verdict_fields": ["judge_result", "absolute_score", "score_type"],
            "private_seed_values": "excluded",
            "private_evaluation": "excluded",
        }

    def __call__(self, feedback):
        projected = super().__call__(feedback)
        evidence = self.collector.evidence[feedback.candidate_id]
        reference = next(ref for ref in evidence.trajectory_refs if ref.startswith("diana://"))
        result = json.loads((self.executor.root / reference[8:] / "result.json").read_text())
        examples = []
        evidence_ids = []
        for row in result["records"]:
            metadata = row.get("score_metadata", {})
            if metadata.get("evaluation_mode") != "public":
                raise ValueError("Non-public ALE verdict reached optimizer feedback")
            evidence_id = f"{reference}/{row['task_id']}/{row.get('sample_index', 0)}"
            evidence_ids.append(evidence_id)
            examples.append(
                {
                    "evidence_id": evidence_id,
                    "task_id": row["task_id"],
                    "problem": row["problem"],
                    "score": float(row["score"]),
                    "judge_result": metadata.get("judge_result"),
                    "absolute_score": metadata.get("absolute_score"),
                    "score_type": metadata.get("score_type"),
                }
            )
        return {
            "per_task": projected["per_task"],
            "examples": examples,
            "evidence_ids": evidence_ids,
        }


class RevisionSearchFeedback(TrainingFeedback):
    def __call__(self, feedback):
        evidence = self.collector.evidence[feedback.candidate_id]
        if evidence.status == "failed":
            if "execution failed (SearchNoSubmission)" in evidence.error:
                raise SearchNoSubmission("No revision yielded eligible public source")
            raise RuntimeError(evidence.error)
        (row,) = self._result(feedback)["records"]
        return {
            "per_task": {row["task_id"]: row["score"]},
            "rounds": row["rounds"],
            "selected_round": row["selected_round"],
        }


# The pinned Diana feedback protocol always reports all 50 official public cases.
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
