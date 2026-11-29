"""Synthetic tool-driven contracts; these are not live-model Skill evaluations."""

from __future__ import annotations

import ast
from dataclasses import asdict

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.bindings.source_search import SourceFileAdapter
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal


def _adapter():
    return SourceFileAdapter(
        SourceWorkspaceMaterializer(
            "a" * 40,
            SourceMutationPolicy(frozenset({SourceSelector("candidate.py", "replace_file")})),
        )
    )


class _Measurements:
    """Score the artifact actually submitted, then attach synthetic training evidence."""

    def __init__(self, adapter, measurements):
        self.adapter = adapter
        self.measurements = measurements
        self.trials_used = 0
        self.executed = []

    def run(self, candidate, *, candidate_id, parent_id=None, timeout_s=None):
        source_value, feedback = self._measurement(candidate, candidate_id)
        self.executed.append((candidate_id, parent_id, source_value))
        self.trials_used += 1
        return feedback

    def restore_trial(self, candidate, *, feedback, candidate_id, parent_id=None, timeout_s=None):
        _, measured = self._measurement(candidate, candidate_id)
        if not isinstance(feedback, SearchTrialFeedback) or digest(asdict(measured)) != digest(
            asdict(feedback)
        ):
            raise ValueError(
                "Restored measurement feedback differs from authoritative fixture data"
            )
        self.trials_used += 1
        return feedback

    def _measurement(self, candidate, candidate_id):
        module = ast.parse(candidate.files["candidate.py"].decode())
        source_value = ast.literal_eval(module.body[0].value)
        scores = self.measurements[source_value]
        return source_value, SearchTrialFeedback(
            candidate_id,
            self.adapter.candidate_digest(candidate),
            sum(scores.values()) / len(scores),
            diagnostics={
                "per_task": scores,
                "evidence_ids": [f"{candidate_id}:synthetic-execution"],
                "examples": [
                    {
                        "task_id": "a",
                        "actual_input": "Compare two synthetic values.",
                        "prediction": source_value,
                        "training_target": "right",
                        "human_note": "Compare numerical values, not string lengths.",
                    }
                ],
                "traces": [{"component": "comparator", "actual_output": source_value}],
            },
        )


def test_measurement_restore_uses_fixture_data_without_running(monkeypatch):
    port = _adapter()
    candidate = SourceTree("a" * 40, {"candidate.py": b"value = 'seed'\n"})
    authority = {"seed": {"a": 0.2, "b": 0.8}}
    measured = _Measurements(port, authority).run(candidate, candidate_id="baseline")
    restored = _Measurements(port, authority)
    monkeypatch.setattr(
        restored, "run", lambda *_args, **_kwargs: pytest.fail("must not run again")
    )

    assert restored.restore_trial(candidate, feedback=measured, candidate_id="baseline") == measured
    assert restored.trials_used == 1
    assert restored.executed == []


class _ScriptedSession:
    identity = {"backend": "synthetic-tool-session"}

    def __init__(self, drive):
        self.drive = drive

    def run(self, prompt, *, system_prompt, skills, tools, on_event=None):
        self.drive({tool.name: tool.handler for tool in tools})
        return OptimizerSessionResult("Synthetic test completed", {}, (), self.identity)


def _diagnose(tools, candidate_id, refs):
    return tools["record_diagnosis"](
        {
            "candidate_id": candidate_id,
            "evidence_ids": refs,
            "finding": "The observed comparator output differs from the authorized target.",
            "hypothesis": "The comparator may be comparing string lengths instead of values.",
            "proposed_change": "Change the comparison mechanism inside candidate.py.",
            "validation_plan": "Compare the same task set and inspect per-task regressions.",
        }
    )


def _propose(tools, parent_id, diagnosis_id, source_value):
    return tools["propose_candidate"](
        {
            "parent_id": parent_id,
            "diagnosis_id": diagnosis_id,
            "files": {"candidate.py": f"value = {source_value!r}\n"},
            "rationale": "Test the diagnosis with an independently evaluated artifact.",
        }
    )


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_authorized_supervision_and_actual_traces_survive_diagnosis_projection(method):
    port = _adapter()
    measurements = _Measurements(port, {"seed": {"a": 0.0}, "child": {"a": 1.0}})

    def drive(tools):
        context = tools["read_context"]({})
        assert context == {"files": {"contract.md": "Compare integer values."}}
        context["files"]["contract.md"] = "tampered"
        assert tools["read_context"]({})["files"]["contract.md"] == "Compare integer values."
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        evidence = tools["read_evidence"]({"candidate_id": "baseline"})
        assert evidence["examples"][0]["training_target"] == "right"
        assert evidence["examples"][0]["human_note"] == (
            "Compare numerical values, not string lengths."
        )
        assert evidence["traces"] == [{"component": "comparator", "actual_output": "seed"}]

        # A model-side edit of a returned object must not alter trusted evidence.
        evidence["examples"][0]["training_target"] = "invented"
        assert (
            tools["read_evidence"]({"candidate_id": "baseline"})["examples"][0]["training_target"]
            == "right"
        )
        diagnosis = _diagnose(tools, "baseline", evidence["evidence_ids"])
        child = _propose(tools, "baseline", diagnosis["diagnosis_id"], "child")["candidate_id"]
        actual = tools["evaluate_candidate"]({"candidate_id": child})
        assert actual["traces"][0]["actual_output"] == "child"

        # A real evidence ID from another candidate still cannot support this one.
        rejection = _diagnose(tools, child, evidence["evidence_ids"])
        assert rejection["status"] == "rejected"
        assert "this candidate" in rejection["error"]
        assert _diagnose(tools, child, actual["evidence_ids"])["diagnosis_id"]
        assert tools["compare_candidates"]({"parent_id": "baseline", "candidate_id": child})[
            "strictly_improved"
        ]
        tools["finish"]({"candidate_id": child, "reason": "Measured improvement on task a."})

    result = AgentWorkflowOptimizer(
        method=method,
        session=_ScriptedSession(drive),
        artifact_adapter=port,
        objective="Maximize the synthetic measured mean.",
        read_only_context={"contract.md": "Compare integer values."},
    ).optimize(
        SourceTree("a" * 40, {"candidate.py": b"value = 'seed'\n"}),
        budget=TrialBudget(2),
        run_trial=measurements,
    )

    assert measurements.executed == [
        ("baseline", None, "seed"),
        ("candidate-0001", "baseline", "child"),
    ]
    diagnoses = result.search_record["diagnoses"]
    assert len(diagnoses) == 2
    assert diagnoses["diagnosis-0001"]["evidence_ids"] == ("baseline:synthetic-execution",)


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_tie_is_not_improvement_and_only_metaharness_can_explore_tied_branch(method):
    port = _adapter()
    measurements = _Measurements(
        port,
        {
            "seed": {"a": 0.8, "b": 0.2},
            "tie": {"a": 0.2, "b": 0.8},
            "better": {"a": 0.9, "b": 0.9},
        },
    )

    def drive(tools):
        baseline = tools["evaluate_candidate"]({"candidate_id": "baseline"})
        diagnosis = _diagnose(tools, "baseline", baseline["evidence_ids"])
        tied = _propose(tools, "baseline", diagnosis["diagnosis_id"], "tie")["candidate_id"]
        evidence = tools["evaluate_candidate"]({"candidate_id": tied})
        comparison = tools["compare_candidates"]({"parent_id": "baseline", "candidate_id": tied})
        assert comparison["mean_delta"] == 0.0
        assert comparison["strictly_improved"] is False
        diagnosis = _diagnose(tools, tied, evidence["evidence_ids"])
        proposal = _propose(tools, tied, diagnosis["diagnosis_id"], "better")
        if method == "gepa":
            assert proposal["status"] == "rejected"
            assert tools["read_state"]({})["frontier"]["sampled_parent_id"] == "baseline"
            tools["finish"]({"candidate_id": "baseline", "reason": "The measured change tied."})
        else:
            improved = tools["evaluate_candidate"]({"candidate_id": proposal["candidate_id"]})
            assert improved["score"] == 0.9
            tools["finish"](
                {"candidate_id": proposal["candidate_id"], "reason": "The tied branch improved."}
            )

    result = AgentWorkflowOptimizer(
        method=method,
        session=_ScriptedSession(drive),
        artifact_adapter=port,
        objective="Maximize the synthetic measured mean.",
    ).optimize(
        SourceTree("a" * 40, {"candidate.py": b"value = 'seed'\n"}),
        budget=TrialBudget(3),
        run_trial=measurements,
    )

    if method == "gepa":
        assert result.search_record["selected"] == "baseline"
        assert measurements.trials_used == 2
    else:
        assert result.search_record["selected"] == "candidate-0002"
        assert measurements.executed[-1] == ("candidate-0002", "candidate-0001", "better")


def test_resume_rejects_changed_case_feedback_even_when_scalar_scores_match(tmp_path):
    port = _adapter()
    baseline = SourceTree("a" * 40, {"candidate.py": b"value = 'seed'\n"})
    path = tmp_path / "search.json"

    def drive(tools):
        measured = tools["evaluate_candidate"]({"candidate_id": "baseline"})
        diagnosis = _diagnose(tools, "baseline", measured["evidence_ids"])
        child = _propose(tools, "baseline", diagnosis["diagnosis_id"], "child")["candidate_id"]
        tools["evaluate_candidate"]({"candidate_id": child})
        tools["finish"]({"candidate_id": child, "reason": "The measured score improved."})

    AgentWorkflowOptimizer(
        method="gepa",
        session=_ScriptedSession(drive),
        artifact_adapter=port,
        objective="Maximize the synthetic measured mean.",
        journal=SearchJournal(path, {}),
    ).optimize(
        baseline,
        budget=TrialBudget(2),
        run_trial=_Measurements(
            port, {"seed": {"a": 0.2, "b": 0.8}, "child": {"a": 0.7, "b": 0.9}}
        ),
    )

    def no_new_session(tools):
        pytest.fail("Completed search replay must not call the optimizer model again")

    resumed = AgentWorkflowOptimizer(
        method="gepa",
        session=_ScriptedSession(no_new_session),
        artifact_adapter=port,
        objective="Maximize the synthetic measured mean.",
        journal=SearchJournal(path, {}, resume=True),
    )
    with pytest.raises(ValueError, match="feedback|projection|measurement"):
        resumed.optimize(
            baseline,
            budget=TrialBudget(2),
            run_trial=_Measurements(
                port, {"seed": {"a": 0.3, "b": 0.7}, "child": {"a": 0.7, "b": 0.9}}
            ),
        )
