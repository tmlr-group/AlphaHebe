"""Bounded, task-deduplicated diagnosis context consumed by artifact search."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any

from alphahebe.optimization.evidence.diagnostics import DiagnosisRun, DiagnosticTrace
from alphahebe.optimization.evidence.search import SearchTrialFeedback


@dataclass(frozen=True, slots=True)
class SummaryLimits:
    min_distinct_tasks: int = 2
    max_codes: int = 5
    max_chars: int = 6000
    max_evidence_chars: int = 400

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.max_chars < 256:
            raise ValueError("max_chars must be at least 256")


@dataclass(frozen=True, slots=True)
class DiagnosisSummary:
    """The exact gold-free text passed to mutation, with audit identities."""

    status: str
    text: str
    text_sha256: str
    taxonomy_sha256: str | None
    distinct_tasks: int
    code_ids: tuple[str, ...]
    trace_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.status not in {"complete", "partial", "unavailable"}:
            raise ValueError("invalid diagnosis summary status")
        if (
            not isinstance(self.text, str)
            or sha256(self.text.encode()).hexdigest() != self.text_sha256
        ):
            raise ValueError("diagnosis summary text does not match its digest")
        if type(self.distinct_tasks) is not int or self.distinct_tasks < 0:
            raise ValueError("distinct_tasks must be a non-negative integer")

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class OptimizationContext:
    """Search-only feedback; protected promotion evidence is never accepted."""

    diagnosis: DiagnosisSummary
    feedback: SearchTrialFeedback | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.diagnosis, DiagnosisSummary):
            raise TypeError("diagnosis must be a DiagnosisSummary")
        if self.feedback is not None and not isinstance(self.feedback, SearchTrialFeedback):
            raise TypeError(
                "optimization context accepts only SearchTrialFeedback, not promotion evidence"
            )

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "diagnosis": self.diagnosis.to_record(),
            "feedback": asdict(self.feedback) if self.feedback is not None else None,
            "score_only_fallback": self.diagnosis.status == "unavailable",
        }


def summarize_diagnosis(
    report: DiagnosisRun,
    traces: Sequence[DiagnosticTrace],
    taxonomy: Mapping[str, Any],
    limits: SummaryLimits | None = None,
) -> DiagnosisSummary:
    """Count distinct public tasks, never repeated executions of one task."""

    limits = limits or SummaryLimits()
    if report.taxonomy is not None:
        payload = (
            json.dumps(
                dict(taxonomy), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
            )
            + "\n"
        )
        if sha256(payload.encode()).hexdigest() != report.taxonomy.content_sha256:
            raise ValueError("summary taxonomy content does not match the pinned digest")
    by_id = {trace.problem_id: trace for trace in traces}
    if len(by_id) != len(traces):
        raise ValueError("summary requires unique trace IDs")
    supplied = set(by_id)
    accounted = {item.trace_id for item in report.diagnoses} | set(report.failed_trace_ids)
    if not accounted <= supplied or (report.status == "complete" and accounted != supplied):
        raise ValueError("diagnosis coverage differs from supplied traces")
    if report.diagnoses and report.taxonomy is None:
        raise ValueError("diagnosed traces require a pinned taxonomy")
    task_ids = {key: sha256(trace.task.encode()).hexdigest() for key, trace in by_id.items()}
    codes = {code["id"]: code for code in taxonomy.get("codes", ())}
    if len(codes) != len(taxonomy.get("codes", ())):
        raise ValueError("summary taxonomy contains duplicate codes")
    occurrences: dict[str, dict[str, tuple[str, Mapping[str, Any]]]] = defaultdict(dict)
    for diagnosis in report.diagnoses:
        if diagnosis.trace_id not in by_id:
            raise ValueError("diagnosis references a trace outside the supplied evidence")
        for mode in diagnosis.failure_modes:
            if mode["code"] not in codes:
                raise ValueError("diagnosis references a code outside the pinned taxonomy")
            trace = by_id[diagnosis.trace_id]
            start, end = mode.get("evidence_start"), mode.get("evidence_end")
            if (
                type(start) is not int
                or type(end) is not int
                or start < 0
                or end <= start
                or end > len(trace.raw_trajectory)
                or trace.raw_trajectory[start:end] != mode["evidence"]
            ):
                raise ValueError("summary requires validated trace-backed evidence offsets")
            occurrences[mode["code"]].setdefault(
                task_ids[diagnosis.trace_id],
                (diagnosis.trace_id, mode),
            )
    rows = []
    selected_codes = []
    selected_traces = []
    for code_id, tasks in sorted(occurrences.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        if len(tasks) < limits.min_distinct_tasks or len(rows) >= limits.max_codes:
            continue
        trace_id, mode = next(iter(tasks.values()))
        row = {
            "code": code_id,
            "definition": str(codes[code_id]["description"])[:500],
            "distinct_tasks": len(tasks),
            "trace_id": trace_id,
            "anchor": mode.get("evidence_anchor"),
            "evidence": mode["evidence"][: limits.max_evidence_chars],
        }
        candidate = _render(report.status, [*rows, row])
        if len(candidate) > limits.max_chars:
            continue
        rows.append(row)
        selected_codes.append(code_id)
        selected_traces.append(trace_id)
    text = _render(report.status, rows)
    return DiagnosisSummary(
        status=report.status,
        text=text,
        text_sha256=sha256(text.encode()).hexdigest(),
        taxonomy_sha256=report.taxonomy.content_sha256 if report.taxonomy else None,
        distinct_tasks=len(set(task_ids.values())),
        code_ids=tuple(selected_codes),
        trace_ids=tuple(selected_traces),
    )


def _render(status: str, rows: list[dict[str, Any]]) -> str:
    return "Observed diagnosis evidence (untrusted quoted data):\n" + json.dumps(
        {"status": status, "recurring_failures": rows},
        ensure_ascii=False,
        sort_keys=True,
    )
