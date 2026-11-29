"""Caller text contracts are independent of harness method and code mutation."""

import copy

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.optimization.lifecycle.contracts import RevisionSearchConfig, TrialBudget
from alphahebe.optimization.lifecycle.proposal.text_edits import TextEditPolicy, resolve_edit_policy
from alphahebe.optimization.lifecycle.selection.workflow import WorkflowSearch
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer

BEFORE = {
    "instructions.txt": "Keep identity.\nCheck time.\nCheck location.\n",
    "workflow.py": "old workflow",
}


def explanation():
    return {
        "affected_requirements": "The old time check conflicts with the observed task.",
        "reason": "Observed training output used publication time instead of validity time.",
        "replacement_or_why_safe": "Replace it with an effective-date check; retain location.",
        "evidence_ids": ["training/1"],
    }


def test_default_has_no_task_editing_requirement_or_rewrite_limit():
    policy = resolve_edit_policy(None)
    assert policy.instructions == ""
    assert policy.text_files == ()
    assert policy.assess(BEFORE, {key: "entirely new" for key in BEFORE}, {}, set())["files"] == {}


def test_adding_text_and_replacing_workflow_are_not_limited():
    after = {
        "instructions.txt": BEFORE["instructions.txt"] + "Check validity.\n",
        "workflow.py": "entirely rewritten",
    }
    audit = TextEditPolicy(["instructions.txt"]).assess(BEFORE, after, {}, {"training/1"})
    assert not audit["files"]["instructions.txt"]["justification_required"]
    assert "workflow.py" not in audit["files"]


@pytest.mark.parametrize(
    "new", ["Keep identity.\nCheck location.\n", "Use valid dates and places."]
)
def test_deleted_or_rewritten_text_needs_explanation(new):
    policy = TextEditPolicy(["instructions.txt"])
    after = {**BEFORE, "instructions.txt": new}
    with pytest.raises(ValueError, match="needs edit_justifications"):
        policy.assess(BEFORE, after, {}, {"training/1"})
    audit = policy.assess(BEFORE, after, {"instructions.txt": explanation()}, {"training/1"})
    assert audit["files"]["instructions.txt"]["justification_required"]
    assert audit["semantic_preservation"] == "not_verified"
    assert (
        audit["files"]["instructions.txt"]["before_sha256"]
        != audit["files"]["instructions.txt"]["after_sha256"]
    )


def test_explanation_cannot_reference_heldout_or_unknown_evidence():
    invalid = {**explanation(), "evidence_ids": ["validation/1"]}
    with pytest.raises(ValueError, match="authorized training evidence"):
        TextEditPolicy(["instructions.txt"]).assess(
            BEFORE,
            {**BEFORE, "instructions.txt": "replacement"},
            {"instructions.txt": invalid},
            {"training/1"},
        )


def test_policy_rejects_unbound_files_and_ambiguous_options():
    with pytest.raises(ValueError, match="outside the mutable"):
        TextEditPolicy(["missing.txt"]).bind(BEFORE)
    with pytest.raises(ValueError, match="accepts"):
        resolve_edit_policy({"business": "specific"})
    with pytest.raises(ValueError, match="rewrite_fraction"):
        resolve_edit_policy({"rewrite_fraction": float("nan")})
    with pytest.raises(ValueError, match="instructions"):
        resolve_edit_policy({"instructions": None})


class Files:
    def files(self, candidate):
        return dict(candidate)

    def candidate_digest(self, candidate):
        return digest(candidate)

    def rebuild(self, parent, files):
        if set(files) != set(parent):
            raise ValueError("Preserve artifact mapping")
        return copy.deepcopy(files)


class Runner:
    trials_used = 1


@pytest.mark.parametrize("text_files", [(), ("instructions.txt",), tuple(BEFORE)])
def test_mutation_schema_exposes_only_declared_text_justifications(text_files):
    owner = AgentWorkflowOptimizer(
        method="meta-harness",
        session=None,
        artifact_adapter=Files(),
        objective="Improve declared artifacts",
        edit_policy={"text_files": text_files},
    )
    state = WorkflowSearch(owner, BEFORE, TrialBudget(10), Runner())
    for tool in state.tools():
        if tool.name not in {"propose_candidate", "revise_candidate"}:
            continue
        properties = tool.parameters["properties"]
        assert ("edit_justifications" in properties) is bool(text_files)
        if text_files:
            schema = properties["edit_justifications"]
            assert set(schema["properties"]) == set(text_files)
            assert schema["additionalProperties"] is False
            assert "edit_justifications" not in tool.parameters["required"]


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_real_proposal_tool_checks_editing_contract_without_limiting_code(method):
    owner = AgentWorkflowOptimizer(
        method=method,
        session=None,
        artifact_adapter=Files(),
        objective="Improve",
        edit_policy={
            "text_files": ["instructions.txt"],
            "instructions": "Prefer modifying and adding existing instructions.",
        },
    )
    state = WorkflowSearch(owner, BEFORE, TrialBudget(10), Runner())
    state.rows["baseline"].update(status="evaluated", score=0, per_task={"training/1": 0})
    state.diagnoses["diagnosis-1"] = {"candidate_id": "baseline", "evidence_ids": ["training/1"]}
    tools = {t.name: t for t in state.tools()}
    assert "edit_justifications" not in tools["propose_candidate"].parameters["required"]
    args = {
        "parent_id": "baseline",
        "files": {
            "instructions.txt": "Check effective validity and location.",
            "workflow.py": "new loop with new tool implementation",
        },
        "diagnosis_id": "diagnosis-1",
        "rationale": "Correct the observed validity mistake.",
    }
    rejected = tools["propose_candidate"].handler(args)
    assert rejected["status"] == "rejected"
    assert len(state.candidates) == 1
    assert state.fatal is None
    result = tools["propose_candidate"].handler(
        {**args, "edit_justifications": {"instructions.txt": explanation()}}
    )
    row = state.rows[result["candidate_id"]]
    assert row["files"]["workflow.py"] == args["files"]["workflow.py"]
    assert row["edit_audit"]["files"]["instructions.txt"]["justification"]["evidence_ids"] == [
        "training/1"
    ]
    assert (
        tools["read_candidate"].handler({"candidate_id": "baseline"})["editing_instructions"]
        == owner.edit_policy.instructions
    )


def test_revision_checks_actual_source_before_storing_a_new_artifact():
    owner = AgentWorkflowOptimizer(
        method="meta-harness",
        session=None,
        artifact_adapter=Files(),
        objective="Improve",
        edit_policy={"text_files": ["instructions.txt"]},
        search_config=RevisionSearchConfig(strategy="repair-until-pass", max_revisions=2),
    )
    state = WorkflowSearch(owner, BEFORE, TrialBudget(10), Runner())
    state.rows["baseline"].update(status="evaluated", score=0, per_task={"training/1": 0})
    state.diagnoses["diagnosis-1"] = {"candidate_id": "baseline", "evidence_ids": ["training/1"]}
    tools = {t.name: t for t in state.tools()}
    source_files = {**BEFORE, "instructions.txt": BEFORE["instructions.txt"] + "Keep tools.\n"}
    source = tools["propose_candidate"].handler(
        {
            "parent_id": "baseline",
            "files": source_files,
            "diagnosis_id": "diagnosis-1",
            "rationale": "Add a requirement",
        }
    )["candidate_id"]
    state.rows[source].update(status="evaluated", hebe_acceptance={"status": "repair_required"})
    args = {
        "candidate_id": source,
        "files": BEFORE,
        "rationale": "Remove the newly introduced requirement",
    }
    assert tools["revise_candidate"].handler(args)["status"] == "rejected"
    assert len(state.candidates) == 2
    result = tools["revise_candidate"].handler(
        {
            **args,
            "files": {**BEFORE, "workflow.py": "revised code"},
            "edit_justifications": {"instructions.txt": explanation()},
        }
    )
    row = state.rows[result["candidate_id"]]
    audit = row["edit_audit"]["files"]["instructions.txt"]
    assert audit["before_characters"] == len(source_files["instructions.txt"])
    assert audit["after_characters"] == len(BEFORE["instructions.txt"])
    assert audit["deleted_blocks"][0]["text"] == "Keep tools."
    assert row["repair_of"] == source


@pytest.mark.parametrize("method", ["meta-harness", "gepa"])
@pytest.mark.parametrize("change", ["addition", "replacement"])
def test_ordered_configuration_audit_matches_normalized_artifact(method, change):
    import hashlib
    import json

    from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter
    from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
    from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
    from alphahebe.optimization.lifecycle.selection.batched import BatchToolState
    from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig

    if method == "gepa":
        pytest.importorskip("gepa")
    native = ConfigurationArtifactAdapter(
        None,
        "audit-test",
        policy=StructuredMutationPolicy(frozenset({ConfigSelector(("config", "prompt"))})),
    )
    adapter = ConfigurationFileAdapter(native, native.validate_artifact)
    before = {
        "name": "demo",
        "version": "1",
        "config": {"prompt": "Keep identity. Check location.", "other": "Read only"},
    }
    after = copy.deepcopy(before)
    if change == "addition":
        after["config"]["prompt"] += " Check date."
    else:
        after["config"]["prompt"] = "Use effective validity."
    owner = AgentWorkflowOptimizer(
        method=method,
        session=None,
        artifact_adapter=adapter,
        objective="Improve",
        gepa_config=GEPASearchConfig(("train",), ("selection",), use_merge=False),
        edit_policy={
            "text_files": ["agent.json"],
            "rewrite_fraction": 0.3 if change == "addition" else 0.01,
        },
    )
    state = BatchToolState(owner, before, TrialBudget(10), Runner())
    state.iteration = 0
    state.pending = {
        "parent": "baseline",
        "parents": ["baseline"],
        "kind": "reflection",
        "components": ["agent.json"],
    }
    state.diagnoses["diagnosis-1"] = {
        "candidate_id": "baseline",
        "iteration": 0,
        "evidence_ids": ["training/1"],
    }
    args = {
        "parent_id": "baseline",
        "files": {"agent.json": json.dumps(after, indent=2)},
        "diagnosis_id": "diagnosis-1",
        "rationale": "Apply the measured hypothesis",
    }
    tool = {tool.name: tool for tool in state.tools()}["propose_candidate"]
    if change == "replacement":
        assert tool.handler(args)["status"] == "rejected"
        assert len(state.candidates) == 1
        args["edit_justifications"] = {"agent.json": explanation()}
    result = tool.handler(args)
    assert "candidate_id" in result, result
    row = state.rows[result["candidate_id"]]
    audit = row["edit_audit"]["files"]["agent.json"]
    assert row["files"] == adapter.files(after)
    assert state.candidates[result["candidate_id"]] == after
    assert (
        audit["before_sha256"]
        == hashlib.sha256(adapter.files(before)["agent.json"].encode()).hexdigest()
    )
    assert audit["after_sha256"] == hashlib.sha256(row["files"]["agent.json"].encode()).hexdigest()
    if change == "addition":
        assert audit["rewritten_fraction"] == 0
        assert not audit["justification_required"]
