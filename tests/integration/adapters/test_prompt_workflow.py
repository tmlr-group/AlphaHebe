"""Prompt bridge preserves provider identity and validation before execution."""

import hashlib

import pytest

from alphahebe.artifacts import (
    ArtifactVersion,
    RolePromptTarget,
    WorkflowCandidateProposal,
    text_digest,
)
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.bindings.prompt_workflow import PromptFileAdapter, PromptWorkflowAdapter
from alphahebe.optimization.evidence import ExecutionEvidence, PostcheckDeadlineCollector
from alphahebe.optimization.lifecycle import WorkflowOptimizationController
from alphahebe.optimization.lifecycle.contracts import TrialBudget


def _provider_digest(text):
    return hashlib.sha256(("provider-schema-v1:" + text).encode()).hexdigest()


def _validate(text):
    if "{query}" not in text or "final_score" not in text:
        raise ValueError("Prompt must preserve its required interface")


class ProviderPromptStore:
    def __init__(self):
        self.texts = {"baseline": "Judge {query} and emit final_score."}

    def version(self, name, parent=None):
        return ArtifactVersion(name, parent, f"memory:{name}", _provider_digest(self.texts[name]))

    def read_prompt(self, version, target):
        assert target.role_id == "judge"
        return self.texts[version.version_id]

    def materialize(self, parent, patch, candidate_id):
        assert patch.before_digest == text_digest(self.texts[parent.version_id])
        self.texts[candidate_id] = patch.after_text
        return self.version(candidate_id, parent.version_id)


def test_prompt_bridge_uses_provider_digest_and_preserves_interface():
    provider = ProviderPromptStore()
    target = RolePromptTarget("judge")
    workflow = PromptWorkflowAdapter(
        provider,
        target,
        digest_text=_provider_digest,
        validate_text=_validate,
        method_id="agent:auto",
    )
    files = PromptFileAdapter(_provider_digest, _validate)
    baseline = provider.version("baseline")
    text = workflow.read_config(baseline)
    assert workflow.candidate_digest(text) == baseline.artifact_digest
    changed = files.rebuild(text, {"prompt.txt": "Judge {query} carefully; emit final_score."})
    workflow.validate_candidate(text, changed, target)
    child = workflow.materialize_workflow(baseline, changed, "candidate-1")
    assert child.artifact_digest == files.candidate_digest(changed)
    assert child.parent_version_id == baseline.version_id
    assert provider.read_prompt(child, target) == changed
    assert provider.read_prompt(baseline, target) == text


def test_prompt_bridge_rejects_invalid_or_out_of_scope_changes():
    provider = ProviderPromptStore()
    target = RolePromptTarget("judge")
    workflow = PromptWorkflowAdapter(
        provider,
        target,
        digest_text=_provider_digest,
        validate_text=_validate,
        method_id="agent:gepa",
    )
    files = PromptFileAdapter(_provider_digest, _validate)
    text = workflow.read_config(provider.version("baseline"))
    with pytest.raises(CandidateValidationError, match="authorized"):
        files.rebuild(text, {"prompt.txt": text, "other.txt": "bad"})
    with pytest.raises(CandidateValidationError, match="required interface"):
        files.rebuild(text, {"prompt.txt": "Just answer."})
    with pytest.raises(ValueError, match="authorized role"):
        workflow.validate_candidate(text, text, RolePromptTarget("other"))


def test_legacy_collector_deadline_adapter_preserves_evidence_and_fails_late(monkeypatch):
    class LegacyCollector:
        def collect(self, version, candidate_id):
            return (version, candidate_id)

    clock = iter((10.0, 10.5, 20.0, 22.0))
    monkeypatch.setattr("alphahebe.optimization.evidence.collector.monotonic", lambda: next(clock))
    adapter = PostcheckDeadlineCollector(LegacyCollector())
    assert adapter.collect("version", "first", timeout_s=1.0) == ("version", "first")
    with pytest.raises(TimeoutError, match="advisory deadline"):
        adapter.collect("version", "second", timeout_s=1.0)


def test_prompt_bridge_runs_controller_with_legacy_collector():
    provider = ProviderPromptStore()
    target = RolePromptTarget("judge")
    workflow = PromptWorkflowAdapter(
        provider,
        target,
        digest_text=_provider_digest,
        validate_text=_validate,
        method_id="agent:auto",
    )
    seen = []

    class LegacyCollector:
        def collect(self, version, candidate_id):
            seen.append((version.artifact_digest, candidate_id))
            score = float("carefully" in provider.read_prompt(version, target))
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=version.artifact_digest,
                evaluator_digest="same-scorer",
                score=score,
            )

    class Method:
        method_id = "agent:auto"

        def optimize(self, incumbent, *, budget, run_trial):
            assert budget.max_trials == 2
            baseline = run_trial.run(incumbent, candidate_id="baseline", timeout_s=5)
            assert baseline.score == 0
            candidate = incumbent.replace("and emit", "carefully and emit")
            changed = run_trial.run(
                candidate, candidate_id="changed", parent_id="baseline", timeout_s=5
            )
            assert changed.score == 1
            return WorkflowCandidateProposal(self.method_id, _provider_digest(incumbent), candidate)

    collector = PostcheckDeadlineCollector(LegacyCollector())
    result = WorkflowOptimizationController(
        Method(),
        workflow,
        budget=TrialBudget(2),
        mutation_policy=target,
        search_collector=collector,
        promotion_collector=collector,
    ).run(provider.version("baseline"))
    assert result.reason == "higher_promotion_score"
    assert result.trial_count == 2
    assert len(seen) == 4
    assert len({artifact for artifact, _ in seen}) == 2
