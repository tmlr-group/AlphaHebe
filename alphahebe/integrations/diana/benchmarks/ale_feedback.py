"""Hebe-owned public ALE optimization feedback projections."""

import json
import re

from alphahebe.evidence.search import SearchNoSubmission
from alphahebe.integrations.diana.search_feedback import TrainingFeedback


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
            "metric": "Official public absolute cost (lower is better for accepted runs)",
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
                raise SearchNoSubmission("Five rounds yielded no eligible public source")
            raise RuntimeError(evidence.error)
        (row,) = self._result(feedback)["records"]
        return {
            "per_task": {row["task_id"]: row["score"]},
            "rounds": row["rounds"],
            "selected_round": row["selected_round"],
        }
