"""Journaled AdaMAST diagnosis of public search traces, never promotion records."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from hashlib import sha256

from alphahebe.integrations.adamast.backend import (
    ADAMAST_VERSION,
    AdaMastBackendConfig,
    AdaMastDiagnosisBackend,
)
from alphahebe.integrations.adamast.validation import load_accepted_taxonomy, taxonomy_digest
from alphahebe.optimization.evidence import DiagnosticTrace
from alphahebe.optimization.evidence.summary import SummaryLimits, summarize_diagnosis

# These are solver-visible Diana message fields, not evaluator/result metadata.
_MESSAGE_FIELDS = {
    "role",
    "content",
    "thinking",
    "type",
    "id",
    "tool",
    "input",
    "tool_use_id",
    "is_error",
    "tool_calls",
}


def diagnostic_traces(rows, candidate_id):
    """Project a TrainingFeedback result using an explicit field allowlist.

    Task and message text are untrusted observed data, not recursively sanitized
    prose. JSON encoding prevents text from forging the line-based event anchors.
    No answer, score, correctness flag or scorer metadata enters this projection.
    """
    traces = []
    for row in rows:
        task_id, sample = row["task_id"], row["sample_index"]
        if not isinstance(task_id, str) or not task_id or type(sample) is not int or sample < 0:
            raise ValueError("Diagnostic input requires a task ID and nonnegative sample index")
        task = row["problem"]
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Diagnostic input requires the original public problem")
        messages = row["trajectory"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("Diagnostic input requires a nonempty public trajectory")
        lines = ["Public task (JSON): " + json.dumps(task, ensure_ascii=False)]
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or message.get("role") not in {
                "system",
                "user",
                "assistant",
                "tool",
                "tool_result",
            }:
                raise ValueError("Unsupported Diana diagnostic message")
            public = {key: value for key, value in message.items() if key in _MESSAGE_FIELDS}
            for key in ("role", "content", "thinking", "type", "id", "tool", "tool_use_id"):
                if key in public and not isinstance(public[key], str):
                    raise ValueError(f"Diagnostic message {key} must be text")
            if "tool_calls" in public:
                calls = public["tool_calls"]
                if not isinstance(calls, list) or any(not isinstance(c, dict) for c in calls):
                    raise ValueError("Malformed Diana tool calls")
                public["tool_calls"] = [
                    {key: call[key] for key in ("id", "tool", "input") if key in call}
                    for call in calls
                ]
            lines.append(
                f"[branch=0 step=solver event=message-{index}]\n"
                + json.dumps(public, sort_keys=True, ensure_ascii=False, allow_nan=False)
            )
        # Diana's canonical message schema supplies no multi-agent handoff proof.
        metadata = {
            "evidence_anchor_schema_version": 1,
            "mast_applicability": {f"MAST-{i}": False for i in range(6, 11)},
            "projection_version": 1,
        }
        identity = json.dumps([candidate_id, task_id, sample], ensure_ascii=False)
        traces.append(
            DiagnosticTrace(sha256(identity.encode()).hexdigest(), task, "\n".join(lines), metadata)
        )
    if not traces or len({trace.problem_id for trace in traces}) != len(traces):
        raise ValueError("Diagnostic input requires nonempty, unique task/sample pairs")
    return tuple(traces)


def diagnosis_configuration(options):
    """Freeze judge-only configuration before any search or model side effect."""
    if not isinstance(options, dict) or set(options) - {
        "provider",
        "model",
        "taxonomy_path",
        "max_trace_chars",
        "max_output_tokens",
        "limits",
    }:
        raise ValueError("Unknown diagnosis options; optimization uses frozen judge-only mode")
    settings = dict(options)
    limits = SummaryLimits(**settings.pop("limits", {}))
    config = AdaMastBackendConfig(enabled=True, freeze=True, **settings)
    taxonomy = load_accepted_taxonomy(config.taxonomy_path) if config.taxonomy_path else None

    identity = {
        "backend": "adamast",
        "version": ADAMAST_VERSION,
        "projection_version": 1,
        "options": asdict(config),
        "limits": asdict(limits),
        "taxonomy_sha256": taxonomy_digest(taxonomy) if taxonomy else None,
        "endpoint_sha256": sha256(os.environ.get("OPENAI_BASE_URL", "").encode()).hexdigest(),
    }
    return config, limits, identity


class DiagnosisFeedback:
    """Augment existing search feedback; persist exactly the consumed summary.

    Each search measurement has a frozen judge-only session. The call journal
    reuses diagnoses on resume and refuses unresolved dispatches. Taxonomy
    generation/refinement is deliberately outside this optimization entrypoint.
    """

    def __init__(
        self, feedback, directory, journal, config, limits, *, trace_provider, run_budget=None
    ):
        if not callable(trace_provider):
            raise TypeError("diagnosis requires an explicit full-trace provider")
        self.feedback, self.directory, self.journal = feedback, directory, journal
        self.trace_provider = trace_provider
        self.config, self.limits = config, limits
        self.run_budget = run_budget
        self.backend = AdaMastDiagnosisBackend(directory, config)
        expected = journal.state["identity"]["diagnosis"]["taxonomy_sha256"]
        if config.taxonomy_path and self.backend.imported_taxonomy_sha256 != expected:
            raise ValueError("Diagnosis taxonomy changed after run identity was frozen")

    def __call__(self, feedback):
        details = self.feedback(feedback)
        traces = self.trace_provider(feedback)
        request = {
            "candidate_id": feedback.candidate_id,
            "artifact_digest": feedback.artifact_digest,
            "traces": [trace.to_adamast_record() for trace in traces],
        }

        def diagnose():
            if self.run_budget is not None and traces:
                self.run_budget.reserve("diagnostics", len(traces))
            iteration_id = "measurement-" + sha256(feedback.candidate_id.encode()).hexdigest()
            with self.backend.iteration(iteration_id) as iteration:
                iteration.diagnose(traces)
            report = iteration.result
            taxonomy = iteration.taxonomy or {}
            if not report.diagnoses:
                report = replace(
                    report,
                    status="unavailable",
                    failed_trace_ids=tuple(t.problem_id for t in traces),
                )
            summary = summarize_diagnosis(report, traces, taxonomy, self.limits)
            return {
                "report": report.to_record(),
                "summary": summary.to_record(),
                "score_only_fallback": summary.status == "unavailable",
            }

        # The journal writes sorted JSON. Keep the first-call ordering identical
        # to reload so the optimizer's exact completion replay stays stable.
        result = json.loads(json.dumps(self.journal.call(request, diagnose), sort_keys=True))
        # Only the bounded, evidence-checked summary enters reflection. Backend
        # errors, rejected judge payloads and artifact locations stay private.
        return {
            **details,
            "diagnosis": result["summary"],
            "score_only_fallback": result["score_only_fallback"],
        }
