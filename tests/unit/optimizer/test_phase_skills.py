"""Phase scopes use real controller tools; constructed sessions make no model calls."""

import json
from dataclasses import asdict

import pytest

from alphahebe.optimization.lifecycle.contracts import RevisionSearchConfig, TrialBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig
from alphahebe.optimization.lifecycle.strategies import parse_features
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.optimization.skills.bindings import compile_bindings
from alphahebe.runs.search_journal import SearchJournal
from tests.fixtures.strategy import BatchTrials, Components


def bindings(*, parent="coverage", diagnosis="trajectory-reflection"):
    return {
        "schema": "alphahebe.phase-skills.v1",
        "diagnosis": "diagnosis/" + diagnosis,
        "mutation": "mutation/full-rewrite",
        "search": {
            "parent_selection": "search/parent-selection/"
            + ("example-coverage" if parent == "coverage" else "archive-guided"),
            "task_selection": "search/task-selection/seeded-shuffle",
            "admission": "search/admission/strict-improvement",
            "continuation": "search/continuation/feedback-only",
        },
        "acceptance": "acceptance/paired-quality",
        "max_sessions": 12,
    }


def features(parent="coverage"):
    return parse_features(
        {
            "acceptance": {"output_checks": False},
            "search": {"parent_selection": parent, "admission": "strict-improvement"},
        }
    )


class PhaseSession:
    identity = {"backend": "constructed-phase-test"}

    def __init__(self):
        self.calls = []

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        view = json.loads(prompt.rsplit("\n", 1)[1])
        phase = view["phase"]
        handlers = {tool.name: tool.handler for tool in tools}
        self.calls.append((phase, tuple(skill.name for skill in skills), set(handlers), view))
        assert "read_state" not in handlers
        assert "evaluate_candidate" not in handlers
        assert "finish" not in handlers
        if phase == "parent_selection":
            handlers["begin_parent_iteration"]({"parent_id": view["frontier"]["members"][0]})
        elif phase == "diagnosis":
            parent = view["pending"]["parent"]
            evidence = handlers["read_evidence"]({"candidate_id": parent})
            handlers["record_diagnosis"](
                {
                    "candidate_id": parent,
                    "evidence_ids": evidence["evidence_ids"],
                    "finding": "Actual authorized training observations",
                    "hypothesis": "Change the first prompt component",
                    "proposed_change": "Revise a",
                    "validation_plan": "Compare the same ordered batch",
                }
            )
        elif phase == "mutation":
            parent = view["pending"]["parent"]
            files = dict(view["artifact"]["files"])
            files["a"] = "improved"
            result = handlers["propose_candidate"](
                {
                    "parent_id": parent,
                    "diagnosis_id": next(iter(view["diagnoses"])),
                    "files": files,
                    "rationale": "Test measured change",
                }
            )
            assert "candidate_id" in result
        else:
            pytest.fail("Code-owned stage must not call the model transport")
        return OptimizerSessionResult("phase done", {"totalTokens": 1}, (), self.identity)

    def run_durable(self, prompt, *, checkpoint, on_checkpoint, **kwargs):
        if checkpoint is not None and checkpoint["phase"] == "completed":
            return OptimizerSessionResult(**checkpoint["result"])
        on_checkpoint({"phase": "running"})
        result = self.run(prompt, **kwargs)
        on_checkpoint({"phase": "completed", "result": asdict(result)})
        return result


def optimizer(session, *, parent="coverage", diagnosis="trajectory-reflection", journal=None):
    return AgentWorkflowOptimizer(
        features=features(parent),
        batch_config=BatchSearchConfig(("x", "y"), ("selection",), 2, max_iterations=1),
        session=session,
        artifact_adapter=Components(),
        objective="Qualify isolated phase handoffs",
        termination_mode="controller",
        skill_bindings=bindings(parent=parent, diagnosis=diagnosis),
        artifact_kind="prompt",
        journal=journal,
    )


@pytest.mark.parametrize("diagnosis", ["trajectory-reflection", "success-failure-contrast"])
def test_original_and_compatible_contrast_recombination_share_real_steps(diagnosis):
    pytest.importorskip("gepa")
    session = PhaseSession()
    runner = BatchTrials(lambda candidate, task: 0.8 if candidate["a"] == "improved" else 0.2)
    result = optimizer(session, diagnosis=diagnosis).optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(6), run_trial=runner
    )
    assert runner.trials_used == 4
    assert runner.calls[1][1] == runner.calls[2][1]
    assert result.search_record["selected"] == "candidate-0001"
    assert [row[0] for row in session.calls] == ["diagnosis", "mutation"]
    assert session.calls[0][1] == ("lifecycle", "diagnosis/" + diagnosis)
    assert session.calls[1][1] == ("lifecycle", "mutation/full-rewrite")
    assert "candidates" not in session.calls[0][3]
    assert result.search_record["identity"]["phase_skills"]["diagnosis"].endswith(diagnosis)


@pytest.mark.parametrize(
    "change",
    [
        {"mutation": "mutation/source-replacement"},
        {"diagnosis": "diagnosis/dependency-feedback"},
        {"diagnosis": "../../AGENTS.md"},
        {"max_sessions": True},
        {"acceptance": "acceptance/repair-preservation"},
    ],
)
def test_phase_binding_preflight_rejects_incompatible_or_unavailable_steps(change):
    value = bindings()
    value.update(change)
    with pytest.raises(ValueError):
        compile_bindings(
            value, features=features(), revisions=RevisionSearchConfig(), artifact_kind="prompt"
        )


def test_phase_bindings_keep_decision_slots_separate():
    value = bindings()
    value["search"]["parent_selection"] = "search/admission/strict-improvement"
    with pytest.raises(ValueError, match="cannot bind"):
        compile_bindings(
            value, features=features(), revisions=RevisionSearchConfig(), artifact_kind="prompt"
        )


def test_phase_session_budget_is_shared_across_transitions():
    pytest.importorskip("gepa")
    session = PhaseSession()
    owner = optimizer(session)
    value = bindings()
    value["max_sessions"] = 2
    owner.skill_bindings = compile_bindings(
        value, features=features(), revisions=RevisionSearchConfig(), artifact_kind="prompt"
    )
    with pytest.raises(RuntimeError, match="Phase session budget"):
        owner.optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(6), run_trial=BatchTrials())
    assert session.calls == []


def test_committed_code_measurement_is_not_repeated_after_segment_crash(tmp_path, monkeypatch):
    pytest.importorskip("gepa")
    from alphahebe.optimization.methods.agent import stages

    original = stages.run_stage
    crashed = False

    def interrupt(owner, state, record, **kwargs):
        nonlocal crashed
        result = original(owner, state, record, **kwargs)
        if record["phase"] == "acceptance" and not crashed:
            crashed = True
            raise RuntimeError("crash after committed measurement")
        return result

    path = tmp_path / "search.json"
    first_runner = BatchTrials(lambda c, t: 0.8 if c["a"] == "improved" else 0.2)
    with monkeypatch.context() as patch:
        patch.setattr(stages, "run_stage", interrupt)
        with pytest.raises(RuntimeError, match="crash after"):
            optimizer(PhaseSession(), journal=SearchJournal(path, {})).optimize(
                {"a": "seed", "b": "seed"}, budget=TrialBudget(6), run_trial=first_runner
            )
    assert first_runner.trials_used == 1
    runner = BatchTrials(lambda c, t: 0.8 if c["a"] == "improved" else 0.2)
    actual_calls = []
    real_run = runner.run
    runner.run = lambda *a, **kw: (actual_calls.append(kw["candidate_id"]), real_run(*a, **kw))[1]
    result = optimizer(PhaseSession(), journal=SearchJournal(path, {}, resume=True)).optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(6), run_trial=runner
    )
    assert runner.trials_used == 4
    assert len(actual_calls) == 3
    assert result.search_record["selected"] == "candidate-0001"


def test_gepa_components_match_static_reference_ordered_selection_and_sampling():
    """Pinned native coverage and epoch sampler keep exact measurement semantics."""
    pytest.importorskip("gepa")

    class ReferenceSession:
        identity = {"backend": "constructed-flat-reference"}

        def run(self, prompt, *, system_prompt, skills, tools, on_event):
            handlers = {tool.name: tool.handler for tool in tools}
            handlers["evaluate_candidate"]({"candidate_id": "baseline"})
            handlers["begin_iteration"]({})
            evidence = handlers["read_evidence"]({"candidate_id": "baseline"})
            diagnosis = handlers["record_diagnosis"](
                {
                    "candidate_id": "baseline",
                    "evidence_ids": evidence["evidence_ids"],
                    "finding": "Actual authorized training observations",
                    "hypothesis": "Change first component",
                    "proposed_change": "Revise a",
                    "validation_plan": "Same ordered batch",
                }
            )
            proposed = handlers["propose_candidate"](
                {
                    "parent_id": "baseline",
                    "diagnosis_id": diagnosis["diagnosis_id"],
                    "files": {"a": "improved", "b": "seed"},
                    "rationale": "Measured change",
                }
            )
            handlers["evaluate_candidate"]({"candidate_id": proposed["candidate_id"]})
            handlers["begin_iteration"]({})
            return OptimizerSessionResult("done", {}, (), self.identity)

    results, traces = [], []
    for staged in (False, True):
        owner = optimizer(PhaseSession() if staged else ReferenceSession())
        owner.features = parse_features(
            {
                "acceptance": {"output_checks": False},
                "search": {
                    "parent_selection": "coverage",
                    "admission": "strict-improvement",
                    "batch_sampling": "epoch-shuffled",
                },
            }
        )
        value = bindings()
        value["search"]["task_selection"] = "search/task-selection/epoch-shuffle"
        owner.skill_bindings = (
            compile_bindings(
                value,
                features=owner.features,
                revisions=owner.search_config,
                artifact_kind="prompt",
            )
            if staged
            else None
        )
        runner = BatchTrials(lambda candidate, task: 0.8 if candidate["a"] == "improved" else 0.2)
        results.append(
            owner.optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(6), run_trial=runner)
        )
        traces.append(runner.calls)
    assert traces[0] == traces[1]
    assert results[0].candidate_config == results[1].candidate_config
    assert results[0].search_record["selected"] == results[1].search_record["selected"]


@pytest.mark.parametrize("candidate_score", [0.2, 0.1])
def test_measured_rejection_is_a_normal_phase_outcome(candidate_score):
    pytest.importorskip("gepa")
    runner = BatchTrials(
        lambda candidate, task: candidate_score if candidate["a"] == "improved" else 0.2
    )
    result = optimizer(PhaseSession()).optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(6), run_trial=runner
    )
    assert result.search_record["selected"] == "baseline"
    assert runner.trials_used == 3
    assert result.search_record["candidates"]["candidate-0001"]["status"] == "rejected"
