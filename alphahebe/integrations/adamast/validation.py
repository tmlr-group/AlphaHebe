"""Validate taxonomy selection and resolve judge evidence to exported events."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

from alphahebe.optimization.evidence import DiagnosticTrace, TraceDiagnosis

_ANCHOR = re.compile(r"(?m)^\[(branch=\d+ step=[^\]\n]+ event=[^\]\n]+)\]")


def load_accepted_taxonomy(path: Path | str) -> dict[str, Any]:
    """Keep the entire public artifact, including the measured codebook."""

    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("status") != "accepted":
        raise ValueError("imported taxonomy must have status='accepted'")
    taxonomy_codes(document)
    taxonomy_json(document)
    return document


def taxonomy_codes(document: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Require the released flat schema; never silently discard invalid codes."""

    values = document.get("codes")
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError("taxonomy must contain a non-empty flat codes list")
    codes: dict[str, Mapping[str, Any]] = {}
    for value in values:
        if not isinstance(value, Mapping):
            raise ValueError("taxonomy codes must be mappings")
        for field in ("id", "name", "description"):
            if not isinstance(value.get(field), str) or not value[field].strip():
                raise ValueError(f"taxonomy code requires non-empty {field}")
        if value["id"] in codes:
            raise ValueError(f"duplicate taxonomy code {value['id']!r}")
        codes[value["id"]] = value
    return codes


def taxonomy_digest(document: Mapping[str, Any]) -> str:
    return sha256(taxonomy_json(document).encode("utf-8")).hexdigest()


def taxonomy_json(document: Mapping[str, Any]) -> str:
    return (
        json.dumps(dict(document), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    )


def validate_judgment(
    payload: Mapping[str, Any],
    trace: DiagnosticTrace,
    taxonomy: Mapping[str, Any],
) -> TraceDiagnosis:
    """Reject unsupported claims instead of converting them into clean negatives."""

    if payload.get("trace_id") != trace.problem_id:
        raise ValueError("AdaMAST judge changed trace identity")
    metadata = payload.get("judge_metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("judge result requires judge_metadata")
    if metadata.get("warnings"):
        raise ValueError("judge reported incomplete or repaired output; inspect upstream warnings")
    modes = payload.get("failure_modes")
    if not isinstance(modes, list):
        raise ValueError("judge result requires a failure_modes list")
    codes = taxonomy_codes(taxonomy)
    mask = trace.metadata.get("mast_applicability", {})
    resolved = []
    seen: set[str] = set()
    for mode in modes:
        if not isinstance(mode, Mapping):
            raise ValueError("failure modes must be mappings")
        code = mode.get("code")
        if not isinstance(code, str) or code not in codes:
            raise ValueError(f"unknown taxonomy code {code!r}")
        if code in seen:
            raise ValueError(f"duplicate fired code {code!r}")
        seen.add(code)
        if isinstance(mask, Mapping) and mask.get(code) is False:
            raise ValueError(f"code {code!r} is inapplicable to the observed Workflow")
        evidence = mode.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("fired code requires a non-empty verbatim evidence excerpt")
        evidence = evidence.strip()
        offset = trace.raw_trajectory.find(evidence)
        if offset < 0:
            raise ValueError(f"evidence for {code!r} does not occur in the exported trace")
        if trace.raw_trajectory.find(evidence, offset + 1) >= 0:
            raise ValueError(f"evidence for {code!r} is ambiguous; include its event anchor")
        anchors = list(_ANCHOR.finditer(trace.raw_trajectory))
        preceding = [item for item in anchors if item.start() <= offset]
        anchor = preceding[-1].group(1) if preceding else None
        if any(offset < item.start() < offset + len(evidence) for item in anchors):
            raise ValueError(f"evidence for {code!r} spans multiple events; cite one event")
        if trace.metadata.get("evidence_anchor_schema_version") and anchor is None:
            raise ValueError(f"evidence for {code!r} does not resolve to an exported event")
        # Store only checked evidence and taxonomy-owned identity/definitions.
        # Free-form model metadata is not a route into the optimizer context.
        resolved.append(
            {
                "code": code,
                "evidence": evidence,
                "evidence_anchor": anchor,
                "evidence_start": offset,
                "evidence_end": offset + len(evidence),
            }
        )
    return TraceDiagnosis(
        trace_id=trace.problem_id,
        failure_modes=tuple(resolved),
        none_apply=payload.get("none_apply"),
        judge_metadata=dict(metadata),
    )
