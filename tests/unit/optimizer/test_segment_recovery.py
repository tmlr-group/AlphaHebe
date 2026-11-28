"""Segment crash boundaries preserve the uninterrupted controller decision."""

from dataclasses import asdict, replace

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.optimization.lifecycle.continuation import OptimizerRecovery
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal
from tests.unit.optimizer.test_recovery import RestorableTrials, propose
from tests.unit.optimizer.test_workflow import Files, complete


class SegmentRuntime:
    """Constructed completed-context cache; no external model is contacted."""

    identity = {"backend": "constructed-segment-recovery"}

    def __init__(self, script):
        self.script = script
        self.model_calls = 0
        self.cached_returns = 0

    def run(self, prompt, *, tools, **kwargs):
        self.model_calls += 1
        self.script({tool.name: tool.handler for tool in tools})
        return OptimizerSessionResult("done", {"total_tokens": 1}, (), self.identity)

    def run_durable(self, prompt, *, checkpoint, on_checkpoint, **kwargs):
        if checkpoint is not None and checkpoint["phase"] == "completed":
            self.cached_returns += 1
            return OptimizerSessionResult(**checkpoint["result"])
        on_checkpoint({"phase": "running"})
        result = self.run(prompt, **kwargs)
        on_checkpoint({"phase": "completed", "result": asdict(result)})
        return result


def interrupt_segment(patch, boundary, *, action=None):
    if boundary == "after_runtime_completed":
        original = OptimizerRecovery._save_context

        def interrupted(owner, context):
            original(owner, context)
            if context["phase"] == "completed":
                raise RuntimeError("Constructed crash after completed runtime snapshot")

        patch.setattr(OptimizerRecovery, "_save_context", interrupted)
    elif boundary == "after_segment_sealed":
        original = OptimizerRecovery.complete_segment

        def interrupted(owner, result, *, transition=None):
            original(owner, result, transition=transition)
            if action is None or transition["action"] == action:
                raise RuntimeError("Constructed crash after segment seal")

        patch.setattr(OptimizerRecovery, "complete_segment", interrupted)
    else:
        from alphahebe.optimization.methods.agent import workflow

        original = workflow._apply_segment_transition

        def interrupted(state, transition):
            outcome = original(state, transition)
            if transition["action"] == action:
                raise RuntimeError("Constructed crash after applying segment transition")
            return outcome

        patch.setattr(workflow, "_apply_segment_transition", interrupted)


def agent_optimizer(path, runtime):
    return AgentWorkflowOptimizer(
        method="gepa",
        session=runtime,
        artifact_adapter=Files(),
        objective="Exercise segment recovery",
        journal=SearchJournal(path, {}, resume=path.exists()),
    )


@pytest.mark.parametrize("finished", [False, True])
def test_sealed_agent_segment_keeps_original_finish_rule(tmp_path, monkeypatch, finished):
    script = complete if finished else propose
    normal, normal_trials = SegmentRuntime(script), RestorableTrials()
    reference = agent_optimizer(tmp_path / "normal.json", normal)
    if finished:
        expected = reference.optimize(
            {"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=normal_trials
        )
    else:
        with pytest.raises(RuntimeError, match="without a valid finish"):
            reference.optimize(
                {"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=normal_trials
            )
    path = tmp_path / "interrupted.json"
    first, first_trials = SegmentRuntime(script), RestorableTrials()
    with monkeypatch.context() as patch:
        interrupt_segment(patch, "after_segment_sealed", action="finish")
        with pytest.raises(RuntimeError, match="after segment seal"):
            agent_optimizer(path, first).optimize(
                {"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=first_trials
            )
    resumed = SegmentRuntime(lambda _tools: pytest.fail("Sealed agent segment must not call model"))
    resumed_trials = RestorableTrials()
    restored = agent_optimizer(path, resumed)
    if finished:
        actual = restored.optimize(
            {"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=resumed_trials
        )
        assert digest(actual.search_record) == digest(expected.search_record)
    else:
        with pytest.raises(RuntimeError, match="without a valid finish"):
            restored.optimize(
                {"prompt.txt": "baseline"}, budget=TrialBudget(2), run_trial=resumed_trials
            )
    assert resumed.model_calls == resumed.cached_returns == 0
    assert normal.model_calls == first.model_calls == 1
    assert first_trials.executions == normal_trials.executions
    assert resumed_trials.executions == []


def classic_fixture(path, runtime, *, rollover):
    pytest.importorskip("gepa")
    from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
    from tests.unit.optimizer.test_gepa_alignment import BatchTrials, Components

    class RestorableBatches(BatchTrials):
        def __init__(self):
            super().__init__(lambda _candidate, _task: 1.0)
            self.executions = []

        def run(self, candidate, **kwargs):
            self.executions.append(kwargs["candidate_id"])
            return super().run(candidate, **kwargs)

    owner = AgentWorkflowOptimizer(
        method="gepa",
        session=runtime,
        artifact_adapter=Components(),
        objective="Exercise perfect-batch segment termination",
        gepa_config=GEPASearchConfig(
            ("train",),
            ("selection",),
            1,
            module_selector="all",
            use_merge=False,
            max_iterations=1,
            skip_perfect_score=True,
            perfect_score=1.0,
        ),
        termination_mode="controller",
        controller_session_rollover=rollover,
        journal=SearchJournal(path, {}, resume=path.exists()),
    )
    return owner, RestorableBatches()


def classic_script(mode):
    def run(tools):
        state = tools["read_state"]({})
        if state["iteration"] == -1:
            tools["evaluate_candidate"]({"candidate_id": "baseline"})
            assert tools["begin_iteration"]({})["status"] == "perfect_batch"
            if mode == "terminated":
                assert tools["begin_iteration"]({})["reason"] == "max_iterations"
        elif mode != "no_progress":
            assert tools["begin_iteration"]({})["reason"] == "max_iterations"

    return run


@pytest.mark.parametrize(
    "mode,rollover,expected_calls",
    [("continue", False, 1), ("no_progress", True, 2)],
)
def test_sealed_controller_segment_does_not_bypass_rollover_or_progress(
    tmp_path, monkeypatch, mode, rollover, expected_calls
):
    normal = SegmentRuntime(classic_script(mode))
    owner, normal_trials = classic_fixture(tmp_path / "normal.json", normal, rollover=rollover)
    with pytest.raises(RuntimeError, match="before controller termination"):
        owner.optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=normal_trials)
    path = tmp_path / "interrupted.json"
    first = SegmentRuntime(classic_script(mode))
    owner, first_trials = classic_fixture(path, first, rollover=rollover)
    with monkeypatch.context() as patch:
        interrupt_segment(patch, "after_segment_sealed", action="controller_finish")
        with pytest.raises(RuntimeError, match="after segment seal"):
            owner.optimize(
                {"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=first_trials
            )
    resumed = SegmentRuntime(lambda _tools: pytest.fail("Original stopping rule must still fail"))
    owner, resumed_trials = classic_fixture(path, resumed, rollover=rollover)
    with pytest.raises(RuntimeError, match="before controller termination"):
        owner.optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=resumed_trials)
    assert normal.model_calls == first.model_calls == expected_calls
    assert resumed.model_calls == resumed.cached_returns == 0
    assert first_trials.executions == normal_trials.executions
    assert resumed_trials.executions == []


@pytest.mark.parametrize(
    "mode,boundary,action,extra_calls,cached_returns",
    [
        ("continue", "after_segment_sealed", "continue", 1, 0),
        ("continue", "after_runtime_completed", None, 1, 1),
        ("terminated", "after_segment_sealed", "controller_finish", 0, 0),
        ("terminated", "after_transition_applied", "controller_finish", 0, 0),
    ],
)
def test_completed_segment_restores_same_selection_and_number_of_model_calls(
    tmp_path, monkeypatch, mode, boundary, action, extra_calls, cached_returns
):
    normal = SegmentRuntime(classic_script(mode))
    owner, normal_trials = classic_fixture(tmp_path / "normal.json", normal, rollover=True)
    expected = owner.optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=normal_trials
    )
    path = tmp_path / "interrupted.json"
    first = SegmentRuntime(classic_script(mode))
    owner, first_trials = classic_fixture(path, first, rollover=True)
    with monkeypatch.context() as patch:
        interrupt_segment(patch, boundary, action=action)
        with pytest.raises(RuntimeError, match="Constructed crash"):
            owner.optimize(
                {"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=first_trials
            )
    resumed = SegmentRuntime(classic_script(mode))
    owner, resumed_trials = classic_fixture(path, resumed, rollover=True)
    actual = owner.optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=resumed_trials
    )
    assert digest(actual.search_record) == digest(expected.search_record)
    assert first.model_calls + resumed.model_calls == normal.model_calls
    assert resumed.model_calls == extra_calls
    assert resumed.cached_returns == cached_returns
    assert first_trials.executions == normal_trials.executions
    assert resumed_trials.executions == []
    assert actual.search_record["selected"] == "baseline"
    assert actual.search_record["termination_reason"] == "max_iterations"


def diagnostic_fixture(path, *, read_only=False):
    pytest.importorskip("gepa")
    from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
    from tests.unit.optimizer.test_gepa_alignment import BatchTrials, Components

    class MeasuredBatches(BatchTrials):
        def __init__(self):
            super().__init__(lambda candidate, _task: float(candidate["a"] == "improved"))
            self.executions = []

        def run(self, candidate, **kwargs):
            self.executions.append(kwargs["candidate_id"])
            result = super().run(candidate, **kwargs)
            details = dict(result.diagnostics)
            details["examples"] = [
                {**example, "output": int(candidate["a"] == "improved")}
                for example in details["examples"]
            ]
            return replace(result, diagnostics=details)

    def script(tools):
        state = tools["read_state"]({})
        if state["iteration"] == -1:
            tools["evaluate_candidate"]({"candidate_id": "baseline"})
            tools["begin_iteration"]({})
            return
        pending = state["pending"]
        assert pending["iteration"] == 0 and "candidate_id" not in pending
        if not state["diagnoses"]:
            evidence = tools["read_evidence"]({"candidate_id": pending["parent"]})
            tools["record_diagnosis"](
                {
                    "candidate_id": pending["parent"],
                    "evidence_ids": evidence["evidence_ids"],
                    "finding": "Observed incorrect output",
                    "hypothesis": "Change the authorized component",
                    "proposed_change": "Improve component a",
                    "validation_plan": "Compare fresh measured output",
                }
            )
            return
        if read_only:
            tools["read_candidate"]({"candidate_id": pending["parent"]})
            return
        diagnosis_id, diagnosis = next(iter(state["diagnoses"].items()))
        if not diagnosis.get("repair_checks"):
            tools["record_repair_checks"](
                {
                    "diagnosis_id": diagnosis_id,
                    "checks": [
                        {
                            "evidence_id": diagnosis["evidence_ids"][0],
                            "kind": "repair",
                            "path": ["output"],
                            "expected": 1,
                        }
                    ],
                }
            )
            return
        proposed = tools["propose_candidate"](
            {
                "parent_id": pending["parent"],
                "files": {"a": "improved", "b": "seed"},
                "diagnosis_id": diagnosis_id,
                "rationale": "Apply the measured diagnosis",
            }
        )
        assert "candidate_id" in proposed
        tools["evaluate_candidate"]({"candidate_id": proposed["candidate_id"]})
        assert tools["begin_iteration"]({})["reason"] == "max_iterations"

    runtime = SegmentRuntime(script)
    owner = AgentWorkflowOptimizer(
        method="gepa",
        session=runtime,
        artifact_adapter=Components(),
        objective="Continue the same iteration after diagnoses and repair checks",
        gepa_config=GEPASearchConfig(
            ("train",), ("selection",), 1, module_selector="all", use_merge=False, max_iterations=1
        ),
        termination_mode="controller",
        controller_session_rollover=True,
        journal=SearchJournal(path, {}, resume=path.exists()),
    )
    return owner, runtime, MeasuredBatches()


def test_diagnosis_and_check_progress_roll_over_and_replay_without_new_measurements(
    tmp_path, monkeypatch
):
    baseline, budget = {"a": "seed", "b": "seed"}, TrialBudget(4)
    reference, normal, normal_trials = diagnostic_fixture(tmp_path / "normal.json")
    expected = reference.optimize(baseline, budget=budget, run_trial=normal_trials)
    assert normal.model_calls == 4
    assert len(normal_trials.executions) == 4
    assert len(expected.search_record["iterations"]) == 1
    assert expected.search_record["selected"] == "candidate-0001"

    path = tmp_path / "interrupted.json"
    owner, first, first_trials = diagnostic_fixture(path)
    original = OptimizerRecovery.complete_segment

    def interrupt_after_checks(recovery, result, *, transition=None):
        original(recovery, result, transition=transition)
        if len(recovery.checkpoint.completed_segments) == 3:
            assert transition == {"action": "continue"}
            raise RuntimeError("Constructed crash after diagnostic segment seal")

    with monkeypatch.context() as patch:
        patch.setattr(OptimizerRecovery, "complete_segment", interrupt_after_checks)
        with pytest.raises(RuntimeError, match="diagnostic segment seal"):
            owner.optimize(baseline, budget=budget, run_trial=first_trials)
    restored, resumed, resumed_trials = diagnostic_fixture(path)
    actual = restored.optimize(baseline, budget=budget, run_trial=resumed_trials)
    assert digest(actual.search_record) == digest(expected.search_record)
    assert first.model_calls + resumed.model_calls == normal.model_calls
    assert first_trials.executions + resumed_trials.executions == normal_trials.executions
    assert len(resumed_trials.executions) == 2


def test_read_only_pending_segment_still_cannot_bypass_controller_termination(tmp_path):
    owner, runtime, trials = diagnostic_fixture(tmp_path / "read-only.json", read_only=True)
    with pytest.raises(RuntimeError, match="unfinished iteration"):
        owner.optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(4), run_trial=trials)
    assert runtime.model_calls == 3
    assert len(trials.executions) == 2


@pytest.mark.parametrize("status", ["proposed", "repair_required", "deferred"])
def test_continuation_view_carries_pending_candidate_without_population_or_effects(status):
    import copy
    import json
    from types import SimpleNamespace

    from alphahebe.optimization.methods.agent.workflow import _continuation_prompt

    snapshot = {
        "pending": {"iteration": 2, "candidate_id": "active"},
        "budget": {"trials_used": 3, "tool_calls_remaining": 9},
        "iteration": 2,
        "active_strategy": {"id": "owned"},
        "candidates": {
            "active": {"score": 10, "status": status, "repair_of": "previous"},
            "unrelated": {"large": "x" * 20000},
        },
        "diagnoses": {"unrelated": "not needed for control context"},
    }
    original = copy.deepcopy(snapshot)
    state = SimpleNamespace(_state=lambda args: snapshot, calls=7)
    prompt = _continuation_prompt("Keep the original objective", state)
    view = json.loads(prompt.split("<continuation-state>\n")[1].split("\n</continuation-state>")[0])
    assert prompt.startswith("Keep the original objective")
    assert view == {
        **{k: snapshot[k] for k in ["pending", "budget", "iteration", "active_strategy"]},
        "candidates": {"active": snapshot["candidates"]["active"]},
    }
    assert "unrelated" not in prompt and len(prompt) < 2500
    if status == "proposed":
        assert "evaluate_candidate with pending.candidate_id" in prompt
        assert "including when it is a revision" in prompt
        assert "requires a revision" not in prompt
    elif status == "repair_required":
        assert "Use revise_candidate with pending.candidate_id" in prompt
        assert "then evaluate the returned new candidate_id" in prompt
        assert "proposed and unmeasured" not in prompt
    else:
        assert "proposed and unmeasured" not in prompt
        assert "requires a revision" not in prompt
    assert state.calls == 7 and snapshot == original


def test_continuation_supplies_only_pending_artifact_files_without_read_tool_effects():
    import copy
    import json
    from types import SimpleNamespace

    from alphahebe.optimization.methods.agent.workflow import _continuation_prompt

    rows = {
        "active": {"files": {"agent.json": '{"config":{"x":1}}'}},
        "other": {"files": {"unrelated": "x" * 20000}},
    }
    before = copy.deepcopy(rows)
    state = SimpleNamespace(
        _state=lambda _: {
            "pending": {"candidate_id": "active"},
            "candidates": {"active": {"status": "repair_required"}},
        },
        rows=rows,
        calls=7,
    )
    prompt = _continuation_prompt("Original objective", state)
    view = json.loads(prompt.split("<continuation-state>\n")[1].split("\n</continuation-state>")[0])
    assert view["candidate_files"] == rows["active"]["files"]
    assert "unrelated" not in prompt and rows == before and state.calls == 7


def test_completed_iteration_continuation_exposes_parent_frontier_without_population():
    import copy
    import json
    from types import SimpleNamespace

    from alphahebe.optimization.methods.agent.workflow import _continuation_prompt

    snapshot = {
        "pending": None,
        "iteration": 0,
        "budget": {"trials_used": 6},
        "active_strategy": {"search": {"parent_selection": "agent"}},
        "frontier": {"members": ["earlier-best"], "sampled_parent_id": None},
        "candidates": {"large-unneeded-population": {"rationale": "x" * 20000}},
    }
    before = copy.deepcopy(snapshot)
    prompt = _continuation_prompt(
        "Original objective", SimpleNamespace(_state=lambda args: snapshot)
    )
    view = json.loads(prompt.split("<continuation-state>\n")[1].split("\n</continuation-state>")[0])
    assert view == {key: value for key, value in snapshot.items() if key != "candidates"}
    assert "begin_parent_iteration" in prompt and "budget_exhausted" in prompt
    assert "return normally" in prompt
    assert "large-unneeded-population" not in prompt
    assert snapshot == before


@pytest.mark.parametrize("proposing", [True, False])
def test_continuation_preserves_last_matching_mutation_rejection_without_effects(proposing):
    import copy
    import json
    from types import SimpleNamespace

    from alphahebe.optimization.methods.agent.workflow import _continuation_prompt

    name = "propose_candidate" if proposing else "revise_candidate"
    key = "parent_id" if proposing else "candidate_id"
    pending = {"parent": "anchor"} if proposing else {"candidate_id": "active"}
    source_id = "anchor" if proposing else "active"

    def rejected(source, content):
        return [
            {
                "kind": "tool_request",
                "name": name,
                "arguments": {key: source, "files": {"a": content}, "rationale": "Original"},
            },
            {
                "kind": "tool_result",
                "name": name,
                "result": {"status": "rejected", "error": content},
            },
        ]

    events = (
        rejected(source_id, "old") + rejected(source_id, "latest") + rejected("other", "foreign")
    )
    before = copy.deepcopy(events)
    snapshot = {"pending": pending, "candidates": {}}
    prompt = _continuation_prompt(
        "Original objective", SimpleNamespace(_state=lambda _: snapshot, events=events)
    )
    view = json.loads(prompt.split("<continuation-state>\n")[1].split("\n</continuation-state>")[0])
    assert view["last_mutation_rejection"] == {
        "name": name,
        "arguments": events[2]["arguments"],
        "result": events[3]["result"],
    }
    assert "foreign" not in prompt and events == before
    assert snapshot == {"pending": pending, "candidates": {}}


def test_continuation_prompt_is_frozen_across_tool_effect_and_completed_runtime_crash(
    tmp_path, monkeypatch
):
    class BindingRuntime(SegmentRuntime):
        def run_durable(self, prompt, *, checkpoint, on_checkpoint, **kwargs):
            if checkpoint is not None:
                assert checkpoint["prompt"] == prompt, (
                    "Recovered prompt must retain the pre-effect view"
                )
                if checkpoint["phase"] == "completed":
                    self.cached_returns += 1
                    return OptimizerSessionResult(**checkpoint["result"])
            on_checkpoint({"phase": "running", "prompt": prompt})
            result = self.run(prompt, **kwargs)
            on_checkpoint({"phase": "completed", "prompt": prompt, "result": asdict(result)})
            return result

    def make(path):
        owner, previous, trials = diagnostic_fixture(path)
        runtime = BindingRuntime(previous.script)
        owner.session = runtime
        return owner, runtime, trials

    baseline, budget = {"a": "seed", "b": "seed"}, TrialBudget(4)
    reference, normal, normal_trials = make(tmp_path / "normal.json")
    expected = reference.optimize(baseline, budget=budget, run_trial=normal_trials)
    path = tmp_path / "interrupted.json"
    owner, first, first_trials = make(path)
    original_save = OptimizerRecovery._save_context

    def interrupt_after_diagnosis(recovery, context):
        original_save(recovery, context)
        if first.model_calls == 2 and context["phase"] == "completed":
            raise RuntimeError("Constructed crash after continuation tool effect")

    with monkeypatch.context() as patch:
        patch.setattr(OptimizerRecovery, "_save_context", interrupt_after_diagnosis)
        with pytest.raises(RuntimeError, match="continuation tool effect"):
            owner.optimize(baseline, budget=budget, run_trial=first_trials)
    restored, resumed, resumed_trials = make(path)
    actual = restored.optimize(baseline, budget=budget, run_trial=resumed_trials)
    assert digest(actual.search_record) == digest(expected.search_record)
    assert resumed.cached_returns == 1
    assert first.model_calls + resumed.model_calls == normal.model_calls
    assert first_trials.executions + resumed_trials.executions == normal_trials.executions
