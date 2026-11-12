"""Unified, read-only candidate history derived from the canonical run ledger.

No scores, best pointers or candidate contents are cached here. A comparison
scope is the entire frozen execution envelope except its per-dispatch label.
Its completeness remains the execution owner's responsibility; this module
cannot attest undeclared model, dataset or remote-service state.
"""

from __future__ import annotations

import base64
import copy
import difflib
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from statistics import mean
from typing import Any

from alphahebe.runs.repository import IntegrityError, RunRepository


def comparison_scope(envelope) -> dict[str, Any]:
    """Keep authority, ordered task occurrences, runtime and declared settings."""
    return json.loads(
        json.dumps(
            copy.deepcopy({key: value for key, value in envelope.items() if key != "candidate_id"}),
            allow_nan=False,
        )
    )


def comparison_scope_id(envelope) -> str:
    value = json.dumps(
        comparison_scope(envelope), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(value.encode()).hexdigest()


class RunHistory:
    """Inspect exact versions and explicitly scoped performance without execution."""

    def __init__(self, repository: RunRepository):
        self.repository = repository

    def version(self, version_id: str, *, include_content: bool = True) -> dict[str, Any]:
        version = self.repository.get_version(version_id)
        payload = self.repository.load_payload(version_id)
        attempt = self.repository.get_attempt(version.proposal_attempt_id)
        result = {
            "version": asdict(version),
            "attempt": asdict(attempt),
            "repair_of": version.mutation.get("repair_of"),
            "payload": {
                "artifact_kind": payload.artifact_kind,
                "provider": payload.provider,
                "media_type": payload.media_type,
                "schema_version": payload.schema_version,
                "codec": payload.codec,
                "codec_version": payload.codec_version,
                "metadata": copy.deepcopy(dict(payload.metadata)),
                "size_bytes": len(payload.content),
            },
        }
        attempts = self.repository.list_attempts(version.run_id) if version.run_id else ()
        details = [
            row
            for row in attempts
            if row.method_id == "candidate-history" and row.proposal.get("version_id") == version_id
        ]
        repair_ids = [
            value
            for value in (
                version.mutation.get("repair_of"),
                *(row.proposal.get("repair_of") for row in details),
            )
            if value is not None
        ]
        if any(not isinstance(value, str) or not value for value in repair_ids):
            raise IntegrityError("candidate repair identity is invalid")
        if len(set(repair_ids)) > 1:
            raise IntegrityError("candidate has conflicting canonical repair identities")
        result["repair_of"] = repair_ids[0] if repair_ids else None
        states = [
            row
            for row in attempts
            if row.method_id == "candidate-state" and row.proposal.get("version_id") == version_id
        ]
        result["state_history"] = [asdict(row) for row in states]
        result["search_state"] = copy.deepcopy(dict(states[-1].proposal)) if states else None
        result["is_current"] = (
            self.repository.current_version(version.run_id) == version_id
            if version.run_id is not None
            else False
        )
        if include_content:
            from alphahebe.runs.restoration import payload_entries

            result["files"] = {}
            for name, entry in payload_entries(payload).items():
                content = entry.content
                item = {
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "size_bytes": len(content),
                    "mode": entry.mode,
                }
                try:
                    item["text"] = content.decode("utf-8")
                except UnicodeDecodeError:
                    item["base64"] = base64.b64encode(content).decode("ascii")
                result["files"][name] = item
        return result

    def inspect(self, run_id: str, *, include_content=False, access_token=None) -> dict[str, Any]:
        """Join every attempt/version/execution without exposing protected evidence."""
        run = self.repository.get_run(run_id)
        versions = self.repository.list_versions(run_id)
        return {
            "run": asdict(run),
            "baseline_version_id": next(
                (version.version_id for version in versions if not version.parent_version_ids), None
            ),
            "current_version_id": self.repository.current_version(run_id),
            "versions": [
                self.version(version.version_id, include_content=include_content)
                for version in versions
            ],
            "attempts": [asdict(attempt) for attempt in self.repository.list_attempts(run_id)],
            "measurements": self.measurements(run_id, access_token=access_token),
            "promotions": [asdict(value) for value in self.repository.list_promotions(run_id)],
            "selections": list(self.repository.list_selections(run_id)),
        }

    def measurements(
        self, run_id: str, *, scope: str | None = None, access_token=None
    ) -> list[dict]:
        """Keep every execution; only evaluation evidence contributes a score."""
        self.repository.get_run(run_id)
        result = []
        for execution in self.repository.list_executions(run_id):
            self.repository.load_payload(execution.artifact_version_id)
            scope_id = comparison_scope_id(execution.envelope)
            if scope is not None and scope != scope_id:
                continue
            row = {
                "execution": asdict(execution),
                "scope_id": scope_id,
                "conditions": comparison_scope(execution.envelope),
                "score": None,
                "per_task": [],
                "evaluator_digest": None,
                "evidence_state": "unavailable",
            }
            authority = execution.envelope.get("authority")
            if authority == "training":
                # A training receipt describes the job, not an evaluation measurement.
                result.append(row)
                continue
            protected = authority == "promotion"
            if protected and access_token is None:
                row["evidence_state"] = "protected"
                result.append(row)
                continue
            if protected:
                saved = self.repository.get_protected_execution(
                    execution.execution_id, access_token=access_token
                )
                reference = saved.protected_evidence_ref
            else:
                reference = execution.evidence_ref
            if reference is None:
                result.append(row)
                continue
            evidence = self.repository.load_execution_evidence(
                execution.execution_id, access_token=access_token
            )
            if (
                evidence.get("artifact_digest")
                != self.repository.get_version(execution.artifact_version_id).artifact_digest
            ):
                raise IntegrityError("measurement evidence refers to different artifact content")
            label = execution.envelope.get("candidate_id")
            if label is not None and evidence.get("candidate_id") != label:
                raise IntegrityError("measurement evidence has a different execution label")
            if evidence.get("status") != execution.status:
                raise IntegrityError("measurement evidence and execution status disagree")
            row["evaluator_digest"] = evidence.get("evaluator_digest")
            row["evidence_state"] = "available"
            if execution.status == "complete":
                score = evidence.get("score")
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                ):
                    raise IntegrityError("complete measurement has no finite canonical score")
                row["score"] = score
                row["per_task"] = _task_scores(evidence, execution.envelope)
            result.append(row)
        return result

    def performance(
        self, run_id: str, *, scope: str, access_token=None, direction="maximize"
    ) -> dict[str, Any]:
        """Rank only within an explicit scope, retaining all attempt denominators.

        A version with failed, pending or unavailable executions is not ranked.
        This conservative reporting rule does not change search admission,
        promotion policy, or artifact adoption. Caller-declared conditions are
        not a proof that remote services really used the declared weights.
        """
        if not isinstance(direction, str) or direction not in {"maximize", "minimize"}:
            raise ValueError("direction must be maximize or minimize")
        if not isinstance(scope, str) or not scope:
            raise ValueError("performance requires an explicit comparison scope")
        rows = self.measurements(run_id, scope=scope, access_token=access_token)
        if not rows:
            raise ValueError("unknown comparison scope")
        evaluators = {
            row["evaluator_digest"]
            for row in rows
            if row["execution"]["status"] == "complete" and row["evaluator_digest"]
        }
        if len(evaluators) > 1:
            raise IntegrityError("comparison scope contains different evaluator identities")
        grouped = {}
        for row in rows:
            grouped.setdefault(row["execution"]["artifact_version_id"], []).append(row)
        summaries = []
        for version_id, measurements in grouped.items():
            counts = dict(Counter(row["execution"]["status"] for row in measurements))
            eligible = all(
                row["execution"]["status"] == "complete"
                and row["evidence_state"] == "available"
                and isinstance(row["evaluator_digest"], str)
                and bool(row["evaluator_digest"])
                for row in measurements
            )
            summaries.append(
                {
                    "version_id": version_id,
                    "execution_count": len(measurements),
                    "status_counts": counts,
                    "eligible": eligible,
                    "ineligible_reason": None
                    if eligible
                    else "failed_pending_or_unverified_measurement",
                    "mean_score": mean(row["score"] for row in measurements) if eligible else None,
                    "execution_ids": [row["execution"]["execution_id"] for row in measurements],
                }
            )
        ranking = sorted(
            (row for row in summaries if row["eligible"]),
            key=lambda row: (
                (-1 if direction == "maximize" else 1) * row["mean_score"],
                row["version_id"],
            ),
        )
        return {
            "scope_id": scope,
            "direction": direction,
            "conditions": rows[0]["conditions"],
            "evaluator_digest": next(iter(evaluators), None),
            "versions": summaries,
            "ranking": ranking,
            "best_version_id": ranking[0]["version_id"] if ranking else None,
            "current_version_id": self.repository.current_version(run_id),
            "ranking_policy": "mean_within_exact_scope; incomplete_versions_excluded",
        }

    def diff(self, before_version_id: str, after_version_id: str) -> dict[str, Any]:
        from alphahebe.runs.restoration import payload_entries

        before = self.repository.load_payload(before_version_id)
        after = self.repository.load_payload(after_version_id)
        old, new = payload_entries(before), payload_entries(after)
        changes = []
        for name in sorted(old.keys() | new.keys()):
            left_entry, right_entry = old.get(name), new.get(name)
            if left_entry == right_entry:
                continue
            left = left_entry.content if left_entry is not None else None
            right = right_entry.content if right_entry is not None else None
            item = {
                "path": name,
                "before_mode": left_entry.mode if left_entry is not None else None,
                "after_mode": right_entry.mode if right_entry is not None else None,
                "before_sha256": _content_digest(left),
                "after_sha256": _content_digest(right),
            }
            try:
                item["diff"] = "".join(
                    difflib.unified_diff(
                        (left or b"").decode("utf-8").splitlines(keepends=True),
                        (right or b"").decode("utf-8").splitlines(keepends=True),
                        fromfile=f"before/{name}",
                        tofile=f"after/{name}",
                    )
                )
            except UnicodeDecodeError:
                item["binary"] = True
            changes.append(item)
        return {
            "before_version_id": before_version_id,
            "after_version_id": after_version_id,
            "payload_changed": before != after,
            "changes": changes,
        }


def _content_digest(content):
    return hashlib.sha256(content).hexdigest() if content is not None else None


def _task_scores(evidence, envelope):
    scores = evidence.get("rewards", [])
    if not isinstance(scores, (list, tuple)):
        raise IntegrityError("measurement rewards must be an ordered sequence")
    if any(
        isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
        for score in scores
    ):
        raise IntegrityError("per-task scores must be finite")
    batch = envelope.get("batch")
    ids = batch.get("example_ids", []) if isinstance(batch, Mapping) else []
    if ids and len(ids) != len(scores):
        raise IntegrityError("measurement rewards do not match ordered batch occurrences")
    return [
        {"occurrence": index, "task_id": ids[index] if ids else None, "score": score}
        for index, score in enumerate(scores)
    ]


__all__ = ["RunHistory", "comparison_scope", "comparison_scope_id"]
