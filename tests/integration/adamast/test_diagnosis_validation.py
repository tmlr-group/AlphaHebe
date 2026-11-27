"""Evidence checks reject observable unsupported claims, not just malformed JSON."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from alphahebe.integrations.adamast.validation import (
    load_accepted_taxonomy,
    validate_judgment,
)
from alphahebe.optimization.evidence import DiagnosticTrace

TAXONOMY = {
    "status": "accepted",
    "codes": [{"id": "MAST-10", "name": "Ignored input", "description": "Ignored handoff."}],
}
TRACE = DiagnosticTrace(
    "one",
    "Calculate the total",
    "[branch=0 step=solve iteration=1 turn=0 event=model_response]\nTotal is 17.\n",
    {"evidence_anchor_schema_version": 1, "mast_applicability": {"MAST-10": True}},
)


def payload(evidence="Total is 17.", **metadata):
    return {
        "trace_id": "one",
        "none_apply": False,
        "failure_modes": [{"code": "MAST-10", "evidence": evidence}],
        "judge_metadata": metadata,
    }


def test_verbatim_evidence_resolves_to_actual_offset_and_event():
    result = validate_judgment(payload(), TRACE, TAXONOMY)
    mode = result.failure_modes[0]
    assert TRACE.raw_trajectory[mode["evidence_start"] : mode["evidence_end"]] == "Total is 17."
    assert mode["evidence_anchor"] == "branch=0 step=solve iteration=1 turn=0 event=model_response"


@pytest.mark.parametrize("evidence", ["The model guessed an answer.", "Total is 18.", ""])
def test_fabricated_or_paraphrased_evidence_is_rejected(evidence):
    with pytest.raises(ValueError, match="evidence"):
        validate_judgment(payload(evidence), TRACE, TAXONOMY)


def test_unknown_code_dropped_upstream_cannot_be_reported_as_clean():
    value = payload(warnings=["unknown code was dropped"])
    value.update(failure_modes=[], none_apply=True)
    with pytest.raises(ValueError, match="incomplete"):
        validate_judgment(value, TRACE, TAXONOMY)


def test_single_role_cannot_fire_coordination_even_with_real_quote():
    trace = replace(TRACE, metadata={"mast_applicability": {"MAST-10": False}})
    with pytest.raises(ValueError, match="inapplicable"):
        validate_judgment(payload(), trace, TAXONOMY)


def test_repeated_quote_must_be_disambiguated_by_anchor():
    trace = replace(TRACE, raw_trajectory=TRACE.raw_trajectory + "Total is 17.\n")
    with pytest.raises(ValueError, match="ambiguous"):
        validate_judgment(payload(), trace, TAXONOMY)


def test_accepted_import_retains_codebook_and_refuses_review_required(tmp_path):
    path = tmp_path / "taxonomy.json"
    document = {**TAXONOMY, "codebook": {"learned_rules": ["Do not infer failures from reward."]}}
    path.write_text(json.dumps(document))
    assert load_accepted_taxonomy(path) == document
    document["status"] = "review_required"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="accepted"):
        load_accepted_taxonomy(path)
