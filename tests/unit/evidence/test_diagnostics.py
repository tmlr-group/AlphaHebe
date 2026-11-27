"""Provider-neutral diagnosis evidence contract tests."""

from __future__ import annotations

import json
from types import MappingProxyType

import pytest

from alphahebe.optimization.evidence import (
    DiagnosisRun,
    DiagnosticTrace,
    TaxonomySnapshot,
    TraceDiagnosis,
)


def test_diagnostic_trace_is_immutable_and_emits_native_adamast_shape() -> None:
    trace = DiagnosticTrace(
        problem_id="one",
        task="public task",
        raw_trajectory="[USER] task",
        metadata={"nested": {"values": [1, 2]}},
    )

    assert isinstance(trace.metadata, MappingProxyType)
    assert isinstance(trace.metadata["nested"], MappingProxyType)
    assert trace.to_adamast_record() == {
        "problem_id": "one",
        "task": "public task",
        "raw_trajectory": "[USER] task",
        "metadata": {"nested": {"values": [1, 2]}},
    }


def test_diagnostic_trace_rejects_non_json_or_non_finite_metadata() -> None:
    with pytest.raises(TypeError, match="non-JSON value"):
        DiagnosticTrace("one", "task", "trace", {"bad": object()})
    with pytest.raises(ValueError, match="finite JSON"):
        DiagnosticTrace("one", "task", "trace", {"bad": float("nan")})


def test_provider_neutral_results_reject_ambiguous_or_broken_states() -> None:
    with pytest.raises(ValueError, match="failure modes or set none_apply"):
        TraceDiagnosis("one")
    with pytest.raises(ValueError, match="none_apply cannot be true"):
        TraceDiagnosis(
            "one",
            failure_modes=({"code": "A-1", "evidence": "observed"},),
            none_apply=True,
        )
    with pytest.raises(ValueError, match="complete diagnosis requires"):
        DiagnosisRun("iteration-1", "complete", "looks complete")


def test_provider_neutral_result_is_immutable_and_json_serializable() -> None:
    taxonomy = TaxonomySnapshot(
        taxonomy_id="mast-v1",
        iteration_id="iteration-1",
        content_sha256="a" * 64,
        artifact_ref="iterations/iteration-1/taxonomy-used.json",
    )
    result = DiagnosisRun(
        iteration_id="iteration-1",
        status="complete",
        reason="diagnosed one trace",
        taxonomy=taxonomy,
        diagnoses=[TraceDiagnosis("one", none_apply=True)],
        artifacts={"run": "iterations/iteration-1/diagnosis-run.json"},
        backend_metadata={"counts": {"traces": 1}},
    )

    assert result.diagnoses == (TraceDiagnosis("one", none_apply=True),)
    assert json.loads(json.dumps(result.to_record()))["status"] == "complete"
    assert DiagnosisRun.from_record(json.loads(json.dumps(result.to_record()))) == result
    with pytest.raises(TypeError):
        result.backend_metadata["counts"]["traces"] = 2


@pytest.mark.parametrize("schema_version", [None, 0, 2])
def test_persisted_diagnosis_requires_its_declared_schema(schema_version):
    record = DiagnosisRun("one", "unavailable", "not configured").to_record()
    if schema_version is None:
        record.pop("schema_version")
    else:
        record["schema_version"] = schema_version
    with pytest.raises(ValueError, match="schema_version"):
        DiagnosisRun.from_record(record)
