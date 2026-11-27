"""Synthetic annotations only: no private dataset fixtures."""

import pytest

from alphahebe.optimization.evidence import training_rationale


@pytest.mark.parametrize(
    ("record", "status", "text"),
    [
        ({}, "missing", None),
        ({"note": None}, "missing", None),
        ({"note": " \n"}, "empty", " \n"),
        ({"note": "  人工说明\n保留原文。 "}, "present", "  人工说明\n保留原文。 "),
    ],
)
def test_preserves_annotation_and_explicit_absence(record, status, text):
    result = training_rationale(record, field="note", source="synthetic:v1", record_id="a")
    assert result["status"] == status
    assert result["text"] == text
    assert result["source"] == "synthetic:v1"
    assert result["source_field"] == "note"
    assert result["record_id"] == "a"
    assert record.get("note") == text


@pytest.mark.parametrize("value", [1, False, [], {}])
def test_rejects_nontext_instead_of_inventing_a_reason(value):
    with pytest.raises(TypeError, match="text or null"):
        training_rationale({"note": value}, field="note", source="v1", record_id="a")


@pytest.mark.parametrize("key", ["field", "source", "record_id"])
def test_requires_provenance(key):
    kwargs = {"field": "note", "source": "v1", "record_id": "a", key: ""}
    with pytest.raises(ValueError, match=key):
        training_rationale({}, **kwargs)
