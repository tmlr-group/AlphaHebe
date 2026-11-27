"""Exercise the real tool protocol with deterministic session and evaluator doubles."""

import copy
from dataclasses import dataclass

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.lifecycle.selection.frontier import coverage_frontier
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal
from tests.fixtures.strategy import choice_id


class Files:
    def files(self, candidate):
        return dict(candidate)

    def candidate_digest(self, candidate):
        return digest(candidate)

    def rebuild(self, parent, files):
        if not isinstance(files, dict) or set(files) != {"prompt.txt"}:
            raise CandidateValidationError("Only prompt.txt is mutable")
        if files == parent:
            raise CandidateValidationError("No change")
        return copy.deepcopy(files)


class Trials:
    def __init__(self, *, fail=False, mismatch=False, changed_tasks=False):
        self.calls = []
        self.fail, self.mismatch, self.changed_tasks = fail, mismatch, changed_tasks

    @property
    def trials_used(self):
        return len(self.calls)

    def run(self, candidate, *, candidate_id, parent_id, timeout_s):
        self.calls.append((candidate_id, parent_id, copy.deepcopy(candidate), timeout_s))
        if self.fail:
            raise RuntimeError("evaluator unavailable")
        value = {"baseline": 0.0, "improved": 1.0, "tie": 0.0, "revised": 2.0}[
            candidate["prompt.txt"]
        ]
        task = "wrong-task" if self.changed_tasks and parent_id else "train-1"
        return SearchTrialFeedback(
            candidate_id,
            "incorrect-digest" if self.mismatch else digest(candidate),
            value,
            diagnostics={
                "per_task": {task: value},
                "evidence_ids": [f"execution:{candidate_id}"],
                "examples": [{"task_id": task, "input": "public input", "score": value}],
            },
        )

    def restore_trial(self, candidate, *, feedback, candidate_id, parent_id, timeout_s):
        assert digest(candidate) == feedback.artifact_digest
        assert candidate_id == feedback.candidate_id
        self.calls.append((candidate_id, parent_id, copy.deepcopy(candidate), timeout_s))
        return feedback


@dataclass
class ScriptedSession:
    script: object
    calls: int = 0

    @property
    def identity(self):
        return {"backend": "constructed-test-double", "version": 1}

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.calls += 1
        assert "legacy optimizer" in system_prompt
        assert {s.name for s in skills} == {"optimize", "diagnose"}
        assert "select_strategy" in system_prompt
        self.script({tool.name: tool.handler for tool in tools})
        return OptimizerSessionResult("done", {}, (), self.identity)


def diagnosis(tools, name="baseline"):
    evidence = tools["read_evidence"]({"candidate_id": name})
    return tools["record_diagnosis"](
        {
            "candidate_id": name,
            "evidence_ids": evidence["evidence_ids"],
            "finding": "The measured training objective is below the target.",
            "hypothesis": "Changing the allowed instruction may improve it.",
            "proposed_change": "Replace only prompt.txt.",
            "validation_plan": "Compare independent evaluations on the identical task.",
        }
    )["diagnosis_id"]


def optimize(script, *, method="gepa", trials=None, journal=None, **options):
    session = ScriptedSession(script)
    runner = trials or Trials()
    max_trials = options.pop("max_trials", 2)
    optimizer = AgentWorkflowOptimizer(
        method=method,
        session=session,
        artifact_adapter=Files(),
        objective="Improve reward",
        journal=journal,
        **options,
    )
    result = optimizer.optimize(
        {"prompt.txt": "baseline"},
        budget=TrialBudget(max_trials),
        run_trial=runner,
    )
    return result, session, runner


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
@pytest.mark.parametrize("configured_search", [True, False])
def test_complete_envelope_also_requires_hebe_revision(method, configured_search):
    class ObservedTrials(Trials):
        def run(self, candidate, **kwargs):
            from dataclasses import replace

            result = super().run(candidate, **kwargs)
            data = copy.deepcopy(dict(result.diagnostics))
            data["examples"][0].update(public_input="fixed input", output="bad")
            return replace(result, diagnostics=data)

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        diag = diagnosis(tools)
        tools["record_repair_checks"](
            {
                "diagnosis_id": diag,
                "checks": [
                    {
                        "evidence_id": "execution:baseline",
                        "kind": "repair",
                        "path": ["output"],
                        "expected": "good",
                    }
                ],
            }
        )
        source = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": {"prompt.txt": "improved"},
                "diagnosis_id": diag,
                "rationale": "Try repair",
            }
        )["candidate_id"]
        first = tools["evaluate_candidate"]({"candidate_id": source})
        assert first["hebe_acceptance"]["status"] == "repair_required"
        assert tools["finish"]({"candidate_id": source, "reason": "Bypass"})["status"] == "rejected"
        revision = tools["revise_candidate"](
            {
                "candidate_id": source,
                "files": {"prompt.txt": "revised"},
                "rationale": "Try another instruction",
            }
        )["candidate_id"]
        second = tools["evaluate_candidate"]({"candidate_id": revision})
        assert second["hebe_acceptance"]["status"] == "rejected"
        assert second["hebe_acceptance"]["unresolved"]
        assert (
            tools["finish"]({"candidate_id": revision, "reason": "Bypass"})["status"] == "rejected"
        )
        tools["finish"]({"candidate_id": "baseline", "reason": "Revision did not improve"})

    from alphahebe.optimization.lifecycle.revisions import RevisionSearchConfig

    options = (
        {"search_config": RevisionSearchConfig("repair-until-pass", 1)}
        if configured_search
        else {"max_repair_attempts": 1}
    )
    result, _, runner = optimize(
        script, method=method, trials=ObservedTrials(), max_trials=3, **options
    )
    assert result.search_record["selected"] == "baseline"
    assert result.search_record["candidates"]["candidate-0002"]["score"] == 2.0
    assert len(runner.calls) == 3


def complete(tools, *, text="improved"):
    assert tools["read_state"]({})["candidates"]["baseline"]["status"] == "proposed"
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    assert tools["read_state"]({})["frontier"]["sampled_parent_id"] == "baseline"
    report = diagnosis(tools)
    name = tools["propose_candidate"](
        {
            "parent_id": "baseline",
            "files": {"prompt.txt": text},
            "rationale": "Test the recorded instruction hypothesis",
            "diagnosis_id": report,
        }
    )["candidate_id"]
    tools["evaluate_candidate"]({"candidate_id": name})
    comparison = tools["compare_candidates"]({"parent_id": "baseline", "candidate_id": name})
    assert comparison["strictly_improved"] == (text == "improved")
    tools["finish"](
        {"candidate_id": name if text == "improved" else "baseline", "reason": "Measured selection"}
    )


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_candidate_reaches_evaluator_and_has_diagnosis_lineage(method):
    result, session, runner = optimize(complete, method=method)
    assert result.candidate_config == {"prompt.txt": "improved"}
    assert [call[2]["prompt.txt"] for call in runner.calls] == ["baseline", "improved"]
    assert runner.calls[1][1] == "baseline"
    record = result.search_record
    assert record["selected"] == "candidate-0001"
    assert record["candidates"]["candidate-0001"]["diagnosis_id"] == "diagnosis-0001"
    assert record["diagnoses"]["diagnosis-0001"]["evidence_ids"] == ("execution:baseline",)
    assert session.calls == 1


def test_gepa_rejects_tied_candidate_but_zero_is_a_real_measurement():
    result, _, _ = optimize(lambda tools: complete(tools, text="tie"))
    assert result.search_record["selected"] == "baseline"
    assert result.search_record["candidates"]["candidate-0001"]["status"] == "evaluated"
    assert result.search_record["frontier"]["members"] == ["baseline"]


def test_unfulfilled_repair_returns_to_diagnosis_with_new_budgeted_candidate(tmp_path):
    class RepairTrials:
        def __init__(self):
            self.calls = []

        @property
        def trials_used(self):
            return len(self.calls)

        def restore_trial(self, candidate, *, feedback, candidate_id, parent_id, timeout_s):
            assert digest(candidate) == feedback.artifact_digest
            assert candidate_id == feedback.candidate_id
            self.calls.append(candidate_id)
            return feedback

        def run(self, candidate, *, candidate_id, parent_id, timeout_s):
            values = {
                "baseline": [0.0, 0.0, 1.0],
                "partial": [0.0, 1.0, 1.0],
                "repaired": [1.0, 1.0, 1.0],
            }[candidate["prompt.txt"]]
            self.calls.append(candidate_id)
            return SearchTrialFeedback(
                candidate_id,
                digest(candidate),
                sum(values) / 3,
                diagnostics={
                    "per_task": {str(i): v for i, v in enumerate(values)},
                    "evidence_ids": [f"{candidate_id}/{i}" for i in range(3)],
                    "examples": [
                        {
                            "task_id": str(i),
                            "public_input": {"text": str(i)},
                            "score": v,
                            "reason": "actual executor observation",
                        }
                        for i, v in enumerate(values)
                    ],
                },
            )

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        parent = "baseline"
        for text, expected_status in [("partial", "unfulfilled"), ("repaired", "passed")]:
            d = diagnosis(tools, parent)
            refs = tools["read_evidence"]({"candidate_id": parent})["evidence_ids"]
            result = tools["record_repair_checks"](
                {
                    "diagnosis_id": d,
                    "checks": [
                        {
                            "evidence_id": refs[0],
                            "kind": "repair",
                            "path": ["score"],
                            "expected": 1.0,
                        },
                        {
                            "evidence_id": refs[2],
                            "kind": "preserve",
                            "path": ["score"],
                            "expected": 1.0,
                        },
                    ],
                }
            )
            assert "checks" in result
            name = tools["propose_candidate"](
                {
                    "parent_id": parent,
                    "diagnosis_id": d,
                    "rationale": "Revise the unmet hypothesis",
                    "files": {"prompt.txt": text},
                }
            )["candidate_id"]
            assert (
                tools["record_repair_checks"]({"diagnosis_id": d, "checks": []})["status"]
                == "rejected"
            )
            measured = tools["evaluate_candidate"]({"candidate_id": name})
            assert measured["repair_acceptance"]["status"] == expected_status
            assert measured["repair_acceptance"]["repair_observation_count"] == 2
            state = tools["read_state"]({})
            assert state["repair_feedback"][name]["status"] == expected_status
            assert state["repair_feedback"][name]["repair_observation_count"] == 2
            observed = tools["read_repair_evidence"]({"candidate_id": name, "occurrence_index": 0})
            assert observed["count"] == 2
            assert observed["example"]["score"] == (0.0 if text == "partial" else 1.0)
            assert observed["example"]["reason"] == "actual executor observation"
            unavailable = tools["read_repair_evidence"](
                {"candidate_id": name, "occurrence_index": 2}
            )
            assert unavailable["status"] == "rejected" and "count=2" in unavailable["error"]
            parent = name
        tools["finish"]({"candidate_id": parent, "reason": "Measured repair achieved"})

    result, _, runner = optimize(
        script,
        method="meta-harness",
        trials=RepairTrials(),
        max_trials=3,
        journal=SearchJournal(tmp_path / "repair.json", {"test": "repair-v1"}),
    )
    assert runner.trials_used == 3
    assert result.search_record["selected"] == "candidate-0002"
    assert result.search_record["candidates"]["candidate-0002"]["parent"] == "candidate-0001"
    replay, session, restored = optimize(
        script,
        method="meta-harness",
        trials=RepairTrials(),
        max_trials=3,
        journal=SearchJournal(tmp_path / "repair.json", {"test": "repair-v1"}, resume=True),
    )
    assert session.calls == 0
    assert restored.trials_used == 3
    assert (
        replay.search_record["repair_observations"] == result.search_record["repair_observations"]
    )
    assert (
        replay.search_record["candidates"]["candidate-0001"]["repair_acceptance"]["status"]
        == "unfulfilled"
    )


def test_auto_switches_methods_without_resetting_population_or_budget():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        assert (
            tools["propose_candidate"](
                {
                    "parent_id": "baseline",
                    "files": {"prompt.txt": "improved"},
                    "rationale": "Need a method",
                    "diagnosis_id": "missing",
                }
            )["status"]
            == "rejected"
        )
        assert tools["select_strategy"](
            {
                "strategy_id": choice_id("gepa"),
                "reason": "Try strict improvement first",
            }
        )["active_strategy_id"] == choice_id("gepa")
        first = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": {"prompt.txt": "improved"},
                "rationale": "Test a measured repair",
                "diagnosis_id": diagnosis(tools),
            }
        )["candidate_id"]
        assert (
            tools["select_strategy"](
                {
                    "strategy_id": choice_id("meta-harness"),
                    "reason": "Inspect another mechanism",
                }
            )["status"]
            == "rejected"
        )
        tools["evaluate_candidate"]({"candidate_id": first})
        assert tools["select_strategy"](
            {
                "strategy_id": choice_id("meta-harness"),
                "reason": "Explore a different branch",
            }
        )["active_strategy_id"] == choice_id("meta-harness")
        state = tools["read_state"]({})
        assert state["budget"]["trials_used"] == 2
        assert state["candidates"][first]["strategy_id"] == choice_id("gepa")
        second = tools["propose_candidate"](
            {
                "parent_id": first,
                "files": {"prompt.txt": "tie"},
                "rationale": "Try a second mechanism",
                "diagnosis_id": diagnosis(tools, first),
            }
        )["candidate_id"]
        tools["evaluate_candidate"]({"candidate_id": second})
        assert tools["read_state"]({})["candidates"][second]["strategy_id"] == choice_id(
            "meta-harness"
        )
        assert tools["select_strategy"](
            {
                "strategy_id": choice_id("gepa"),
                "reason": "Return to strict search",
            }
        )["active_strategy_id"] == choice_id("gepa")
        assert tools["read_state"]({})["budget"]["trials_used"] == 3
        assert (
            tools["finish"](
                {
                    "candidate_id": first,
                    "reason": "Best measured reward",
                }
            )["status"]
            == "search_complete"
        )

    result, _, runner = optimize(script, method="auto", max_trials=3)
    assert result.candidate_config == {"prompt.txt": "improved"}
    assert runner.trials_used == 3
    assert [row["strategy_id"] for row in result.search_record["strategy_history"]] == [
        choice_id(name)
        for name in [
            "gepa",
            "meta-harness",
            "gepa",
        ]
    ]
    assert [row["trials_used"] for row in result.search_record["strategy_history"]] == [1, 2, 3]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"fail": True}, "unavailable"),
        ({"mismatch": True}, "submitted candidate"),
        ({"changed_tasks": True}, "different tasks"),
    ],
)
def test_failed_or_mismatched_execution_never_becomes_success(options, message):
    with pytest.raises((ValueError, RuntimeError), match=message):
        optimize(complete, trials=Trials(**options))


def test_caught_evaluator_error_still_invalidates_session():
    def script(tools):
        try:
            tools["evaluate_candidate"]({"candidate_id": "baseline"})
        except RuntimeError:
            pass

    with pytest.raises(RuntimeError, match="controlled tool operation failed"):
        optimize(script, trials=Trials(fail=True))


def test_missing_finish_and_no_candidate_are_not_success():
    with pytest.raises(RuntimeError, match="without a valid finish"):
        optimize(lambda tools: None)

    def baseline_only(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        assert (
            tools["finish"]({"candidate_id": "baseline", "reason": "stop"})["status"] == "rejected"
        )

    with pytest.raises(RuntimeError, match="without a valid finish"):
        optimize(baseline_only)


def test_evidence_refs_and_mutation_scope_enforced_before_evaluation():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        bad = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": ["promotion:private"],
                "finding": "bad",
                "hypothesis": "bad",
                "proposed_change": "bad",
                "validation_plan": "bad",
            }
        )
        assert bad["status"] == "rejected"
        report = diagnosis(tools)
        assert (
            tools["propose_candidate"](
                {
                    "parent_id": "baseline",
                    "files": {"scorer.py": "return 1"},
                    "rationale": "bad",
                    "diagnosis_id": report,
                }
            )["status"]
            == "rejected"
        )
        assert tools["evaluate_candidate"]({"candidate_id": "baseline"})["status"] == "rejected"

    with pytest.raises(RuntimeError, match="without a valid finish"):
        optimize(script)


def test_call_budget_is_enforced_outside_the_skill():
    with pytest.raises(RuntimeError, match="tool-call budget"):
        optimize(lambda tools: [tools["read_state"]({}) for _ in range(3)], max_tool_calls=2)


def test_proposals_reserve_budget_so_an_extra_proposal_cannot_block_finish():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        report = diagnosis(tools)
        request = {
            "parent_id": "baseline",
            "files": {"prompt.txt": "improved"},
            "rationale": "Use the single remaining trial",
            "diagnosis_id": report,
        }
        name = tools["propose_candidate"](request)["candidate_id"]
        extra = tools["propose_candidate"]({**request, "files": {"prompt.txt": "tie"}})
        assert extra["status"] == "rejected"
        assert "unreserved evaluation budget" in extra["error"]
        tools["evaluate_candidate"]({"candidate_id": name})
        assert (
            tools["finish"]({"candidate_id": name, "reason": "Best measured"})["status"]
            == "search_complete"
        )

    result, _, runner = optimize(script)
    assert result.candidate_config == {"prompt.txt": "improved"}
    assert runner.trials_used == 2


def test_frontier_uses_reduced_best_example_coverage_not_vector_dominance():
    values = {"p0": [1, 0, 0], "p1": [0, 1, 0], "p2": [0, 0, 1], "p3": [1, 1, 0]}
    result = coverage_frontier(
        {
            name: {
                "per_task": dict(zip(("a", "b", "c"), scores, strict=True)),
                "score": sum(scores) / 3,
            }
            for name, scores in values.items()
        },
        seed=0,
    )
    assert result["members"] == ["p2", "p3"]
    assert result["coverage"] == {"p2": 1, "p3": 2}


def test_completed_session_replays_candidates_and_measurements_without_a_model(tmp_path):
    identity = {"test": 1}
    path = tmp_path / "method.json"
    original, _, _ = optimize(complete, journal=SearchJournal(path, identity))

    def must_not_run(tools):
        pytest.fail("Completed session must not call the model again")

    replay, session, runner = optimize(
        must_not_run, journal=SearchJournal(path, identity, resume=True)
    )
    assert replay.candidate_config == original.candidate_config
    assert session.calls == 0
    assert runner.trials_used == 2
    assert (tmp_path / "method.events.jsonl").read_text().count('"kind":"tool_request"') > 0


def test_interrupted_session_without_completed_tools_can_resume(tmp_path):
    path = tmp_path / "method.json"
    identity = {"test": 1}

    def interrupted(tools):
        raise TimeoutError("Constructed connection interruption before any tool")

    with pytest.raises(TimeoutError):
        optimize(interrupted, journal=SearchJournal(path, identity))
    result, _, runner = optimize(complete, journal=SearchJournal(path, identity, resume=True))
    assert result.candidate_config == {"prompt.txt": "improved"}
    assert runner.trials_used == 2


@pytest.mark.parametrize("changed", ["strategy", "budget"])
def test_resume_rejects_changed_revision_search_before_model_or_evaluation(tmp_path, changed):
    from alphahebe.optimization.lifecycle.contracts import RevisionSearchConfig

    path = tmp_path / "search-config.json"
    identity = {"test": "revision-search"}
    original = RevisionSearchConfig("repair-until-pass", 1)
    optimize(complete, journal=SearchJournal(path, identity), search_config=original)
    different = (
        RevisionSearchConfig()
        if changed == "strategy"
        else RevisionSearchConfig("repair-until-pass", 2)
    )

    def must_not_run(tools):
        pytest.fail("Changed search configuration must fail before a model call")

    runner = Trials()
    with pytest.raises(ValueError, match="identity"):
        optimize(
            must_not_run,
            journal=SearchJournal(path, identity, resume=True),
            trials=runner,
            search_config=different,
        )
    assert runner.trials_used == 0
