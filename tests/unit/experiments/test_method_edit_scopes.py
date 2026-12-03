"""Method names bind distinct mutable artifacts; they do not grant shared code access."""

import copy

import pytest

from alphahebe.workflows.baselines.unified import UnifiedSpecificationError, compile_config
from tests.unit.experiments.test_unified_baseline import textgrad_config


@pytest.mark.parametrize(
    "method,artifact,kind",
    [
        ("gepa", {"kind": "prompt", "prompt": "base"}, "prompt"),
        ("textgrad", {"kind": "prompt", "prompt": "base"}, "prompt"),
        (
            "skillopt",
            {"kind": "skill", "skill": {"name": "solver", "instructions": "skill"}},
            "skill",
        ),
        ("aflow", {"kind": "workflow", "workflow": {"nodes": []}}, "workflow"),
        (
            "meta_harness",
            {
                "kind": "source",
                "source": {
                    "workspace": "/tmp/harness",
                    "entrypoint": "harness.json",
                    "edit_scope": "full_harness",
                },
            },
            "harness",
        ),
    ],
)
def test_each_method_reports_its_edit_scope(method, artifact, kind):
    raw = textgrad_config()
    raw.update(method=method, artifact=artifact)
    if method == "meta_harness":
        raw["internal_models"] = {"proposer": {"kind": "codex"}}
    plan = compile_config(raw)
    assert plan.resolved["edit_scope"]["kind"] == kind
    assert plan.search == compile_config(copy.deepcopy(raw)).search


@pytest.mark.parametrize(
    "method,artifact",
    [
        ("gepa", {"kind": "source"}),
        ("textgrad", {"kind": "workflow"}),
        ("skillopt", {"kind": "prompt", "prompt": "not a skill slot"}),
        ("aflow", {"kind": "prompt", "prompt": "not a workflow"}),
    ],
)
def test_method_cannot_claim_a_different_editable_artifact(method, artifact):
    raw = textgrad_config()
    raw.update(method=method, artifact=artifact)
    with pytest.raises(UnifiedSpecificationError):
        compile_config(raw)


def test_legacy_meta_harness_entrypoint_profile_remains_explicit():
    raw = textgrad_config()
    raw.update(
        method="meta_harness",
        artifact={
            "kind": "source",
            "source": {
                "workspace": "/tmp/harness",
                "entrypoint": "candidate.ts",
            },
        },
        internal_models={"proposer": {"kind": "codex"}},
    )
    assert compile_config(raw).resolved["edit_scope"] == {
        "kind": "harness",
        "route": "candidate_ts",
        "profile": "entrypoint",
    }


def test_route_switch_changes_only_meta_harness_source_binding():
    raw = textgrad_config()
    raw.update(
        method="meta_harness",
        artifact={
            "kind": "source",
            "edit_route": "vanilla",
            "edit_scope": "harness",
            "source": {"workspace": "/tmp/harness", "entrypoint": "harness.json"},
        },
        internal_models={"proposer": {"kind": "codex"}},
    )
    vanilla = compile_config(raw)
    raw["artifact"].update(
        edit_route="candidate_ts",
        source={"workspace": "/tmp/harness", "entrypoint": "candidate.ts"},
    )
    candidate = compile_config(raw)
    assert vanilla.artifact["source"]["edit_scope"] == "full_harness"
    assert candidate.artifact["source"]["edit_scope"] == "entrypoint"
    assert vanilla.target == candidate.target
    assert vanilla.search == candidate.search
    assert vanilla.measurement == candidate.measurement
    assert vanilla.internal_models == candidate.internal_models


def test_scope_table_cannot_expand_a_prompt_method_to_harness_source():
    raw = textgrad_config()
    raw["artifact"].update(edit_route="vanilla", edit_scope="harness")
    with pytest.raises(UnifiedSpecificationError, match="textgrad edits prompt"):
        compile_config(raw)
