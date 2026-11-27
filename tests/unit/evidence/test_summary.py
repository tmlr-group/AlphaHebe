import json
from dataclasses import replace
from hashlib import sha256

import pytest

from alphahebe.optimization.evidence import (
    DiagnosisRun,
    DiagnosticTrace,
    TaxonomySnapshot,
    TraceDiagnosis,
)
from alphahebe.optimization.evidence.summary import SummaryLimits, summarize_diagnosis


def inputs(tasks):
    traces = [
        DiagnosticTrace(str(i), task, "An observable failure.") for i, task in enumerate(tasks)
    ]
    diagnoses = tuple(
        TraceDiagnosis(
            trace.problem_id,
            (
                {
                    "code": "C.1",
                    "evidence": trace.raw_trajectory,
                    "evidence_start": 0,
                    "evidence_end": len(trace.raw_trajectory),
                },
            ),
        )
        for trace in traces
    )
    taxonomy = {"codes": [{"id": "C.1", "description": "Check the observed constraint."}]}
    digest = sha256((json.dumps(taxonomy, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
    report = DiagnosisRun(
        "one", "complete", "ok", TaxonomySnapshot("t", "one", digest, "t.json"), diagnoses
    )
    return report, traces, taxonomy


def test_repeated_executions_do_not_manufacture_cross_task_recurrence():
    summary = summarize_diagnosis(*inputs(["same task"] * 20))
    assert summary.distinct_tasks == 1
    assert summary.code_ids == ()


def test_two_tasks_supply_bounded_auditable_context():
    summary = summarize_diagnosis(*inputs(["task A", "task B"]), SummaryLimits(max_chars=600))
    assert summary.code_ids == ("C.1",)
    assert len(summary.text) <= 600
    assert summary.text_sha256 == sha256(summary.text.encode()).hexdigest()


def test_summary_rechecks_offsets_before_exposing_evidence_to_mutation():
    report, traces, taxonomy = inputs(["one", "two"])
    traces[0] = replace(traces[0], raw_trajectory="different observation")
    with pytest.raises(ValueError, match="offsets"):
        summarize_diagnosis(report, traces, taxonomy)


def test_summary_refuses_a_changed_codebook_even_when_code_ids_match():
    report, traces, taxonomy = inputs(["one", "two"])
    taxonomy["codes"][0]["description"] = "Different meaning"
    with pytest.raises(ValueError, match="pinned digest"):
        summarize_diagnosis(report, traces, taxonomy)


def test_optimization_context_rejects_protected_execution_evidence():
    from alphahebe.optimization.evidence import ExecutionEvidence
    from alphahebe.optimization.evidence.summary import OptimizationContext

    summary = summarize_diagnosis(*inputs(["one", "two"]))
    with pytest.raises(TypeError, match="SearchTrialFeedback"):
        OptimizationContext(summary, ExecutionEvidence("protected", "complete", score=1))


@pytest.mark.parametrize("change", ["missing", "unknown_failed", "overflow"])
def test_summary_rejects_unaccounted_or_out_of_bounds_evidence(change):
    report, traces, taxonomy = inputs(["one", "two"])
    if change == "missing":
        report = replace(report, diagnoses=report.diagnoses[:1])
    elif change == "unknown_failed":
        report = replace(report, status="partial", failed_trace_ids=("unknown",))
    else:
        mode = dict(report.diagnoses[0].failure_modes[0])
        mode["evidence_end"] += 100
        report = replace(report, diagnoses=(TraceDiagnosis("0", (mode,)), report.diagnoses[1]))
    with pytest.raises(ValueError, match="coverage|offsets"):
        summarize_diagnosis(report, traces, taxonomy)


def test_taxonomy_must_belong_to_the_diagnosed_iteration():
    report, _, _ = inputs(["one"])
    with pytest.raises(ValueError, match="different iteration"):
        replace(report, iteration_id="another")
