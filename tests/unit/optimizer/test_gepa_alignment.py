"""Classic GEPA mechanism checks with explicit constructed task evaluations."""

import copy
from dataclasses import replace

import pytest

from tests.fixtures.strategy import (
    BatchTrials,
    Components,
    Session,
    choice_id,
    score,
)

pytest.importorskip("gepa")

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import training_rationale
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
@pytest.mark.parametrize(
    "early_pass,quality_regression", [(True, False), (False, False), (True, True)]
)
@pytest.mark.parametrize("revisions", [2, 10])
@pytest.mark.parametrize("extra_score_mode", ["net-improvement", "accuracy"])
def test_sequential_search_runs_all_revisions_then_admits_earlier_best(
    method, early_pass, quality_regression, revisions, tmp_path, extra_score_mode
):
    from alphahebe.optimization.lifecycle.contracts import RevisionSearchConfig

    class Observed(BatchTrials):
        def run(self, candidate, **kwargs):
            result = super().run(candidate, **kwargs)
            data = copy.deepcopy(dict(result.diagnostics))
            for index, example in enumerate(data["examples"]):
                example.update(
                    public_input={"text": "frozen"},
                    agreement=int(data["scores"][index] >= 0.5),
                    output=1 if early_pass and candidate["a"] == "best" else 0,
                )
            return replace(result, diagnostics=data)

    def scoring(candidate, task):
        if quality_regression:
            return 1.0 if candidate["a"] == "seed" else 0.5 if candidate["a"] == "best" else 0.0
        return 1.0 if candidate["a"] == "best" else 0.0

    runner = Observed(scoring)

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        tools["select_strategy"](
            {"strategy_id": choice_id(method), "reason": "Fixed method for strategy test"}
        )
        step = (
            tools["begin_iteration"]({})
            if method == "gepa"
            else tools["begin_parent_iteration"]({"parent_id": "baseline"})
        )
        diagnosis = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Wrong output",
                "hypothesis": "Improve allowed component",
                "proposed_change": "Revise component",
                "validation_plan": "Measured outputs",
            }
        )["diagnosis_id"]
        tools["record_repair_checks"](
            {
                "diagnosis_id": diagnosis,
                "checks": [
                    {
                        "evidence_id": step["evidence"]["evidence_ids"][0],
                        "kind": "repair",
                        "path": ["output"],
                        "expected": 1,
                    }
                ],
            }
        )
        source = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": {"a": "best", "b": "seed"},
                "diagnosis_id": diagnosis,
                "rationale": "Initial hypothesis",
            }
        )["candidate_id"]
        first = tools["evaluate_candidate"]({"candidate_id": source})
        assert first["status"] == "repair_required"
        assert first["hebe_acceptance"]["unresolved"] is not early_pass
        action = first["hebe_acceptance"]["next_action"]
        assert "revise_candidate" in action and "evaluate_candidate" in action
        assert "inherits the original diagnosis and frozen checks" in action
        assert "Checks may remain unresolved" in action
        before_diagnosis = runner.trials_used
        rejected = tools["record_diagnosis"](
            {
                "candidate_id": source,
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Diagnosing the revision instead of the comparison parent",
                "hypothesis": "Change its measured output",
                "proposed_change": "Revise allowed content",
                "validation_plan": "Measure it again",
            }
        )
        assert rejected["status"] == "rejected"
        assert "'baseline'" in rejected["error"] and source in rejected["error"]
        assert "revise_candidate" in rejected["error"]
        assert "inherited diagnosis and frozen checks" in rejected["error"]
        assert runner.trials_used == before_diagnosis
        for attempt in range(1, revisions + 1):
            if attempt == 2:
                before_duplicate = runner.trials_used
                duplicate = tools["revise_candidate"](
                    {
                        "candidate_id": source,
                        "files": {"a": "best", "b": "seed"},
                        "rationale": "Restore the earlier measured draft",
                    }
                )
                assert duplicate["status"] == "rejected"
                assert "existing candidate 'candidate-0001'" in duplicate["error"]
                assert "not only from its source" in duplicate["error"]
                assert "Use read_candidate" in duplicate["error"]
                assert runner.trials_used == before_duplicate
            source = tools["revise_candidate"](
                {
                    "candidate_id": source,
                    "files": {"a": f"alternative-{attempt}", "b": "seed"},
                    "rationale": "Continue configured search despite an earlier better result",
                }
            )["candidate_id"]
            observed = tools["evaluate_candidate"]({"candidate_id": source})
            repair = observed["repair_acceptance"]
            assert repair["requires_repair"] and repair["status"] == "unfulfilled"
            assert "hebe_acceptance.next_action" in repair["next_action"]
            assert "Re-diagnose" not in repair["next_action"]
            if attempt < revisions:
                assert observed["status"] == "repair_required"
        assert observed["search_selection"]["selected"] == "candidate-0001"
        assert "controller already ranked" in observed["hebe_acceptance"]["next_action"]
        assert "budget_exhausted" in observed["hebe_acceptance"]["next_action"]
        assert observed["search_selection"]["accepted"]
        assert observed["status"] == "rejected"
        assert tools["begin_iteration"]({})["reason"] == "max_iterations"

    owner = AgentWorkflowOptimizer(
        method="auto",
        session=Session(script),
        artifact_adapter=Components(),
        objective="Complete bounded search and select composite best",
        journal=SearchJournal(tmp_path / "chain.json", {"test": "composite-chain"}),
        search_config=RevisionSearchConfig(
            "sequential-repair", revisions, extra_score_mode=extra_score_mode
        ),
        termination_mode="controller",
        gepa_config=GEPASearchConfig(
            ("t0", "t1", "t2", "t3"),
            ("held",),
            2,
            module_selector="all",
            use_merge=False,
            max_iterations=1,
            preservation_batch_size=2,
        ),
    )
    result = owner.optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(3 * revisions + 8), run_trial=runner
    )
    record = result.search_record
    assert record["selected"] == ("baseline" if quality_regression else "candidate-0001")
    comparisons = [m for m in record["measurements"] if m["phase"] == "paired_comparison"]
    assert len(comparisons) == revisions + 1
    assert len({digest(m["batch"]) for m in comparisons}) == 1
    assert record["candidates"]["candidate-0001"]["admission"]["accepted"]
    assert record["candidates"]["candidate-0001"]["hebe_acceptance"]["unresolved"] is not early_pass
    if quality_regression and method == "gepa":
        admission = record["candidates"]["candidate-0001"]["admission"]
        assert admission["policy_would_accept"] is False
        assert admission["criterion"] == "revision-composite"
    assert len(record["iterations"]) == 1

    class Replay(Observed):
        def run(self, candidate, **kwargs):
            pytest.fail("Completed chain must restore measurements, not execute tasks again")

    owner.session = Session(lambda tools: pytest.fail("Completed chain must not call the model"))
    owner.journal = SearchJournal(tmp_path / "chain.json", {"test": "composite-chain"}, resume=True)
    replay = owner.optimize(
        {"a": "seed", "b": "seed"},
        budget=TrialBudget(3 * revisions + 8),
        run_trial=Replay(runner.scoring),
    )
    assert replay.search_record["selected"] == record["selected"]
    assert replay.search_record["iterations"] == record["iterations"]
    assert replay.search_record["candidates"] == record["candidates"]

    from dataclasses import replace as replace_config

    owner.search_config = replace_config(
        owner.search_config,
        extra_score_mode="accuracy" if extra_score_mode == "net-improvement" else "net-improvement",
    )
    owner.journal = SearchJournal(tmp_path / "chain.json", {"test": "composite-chain"}, resume=True)
    with pytest.raises(ValueError):
        owner.optimize(
            {"a": "seed", "b": "seed"},
            budget=TrialBudget(3 * revisions + 8),
            run_trial=Replay(runner.scoring),
        )


@pytest.mark.parametrize("succeeds", [True, False])
@pytest.mark.parametrize("configured_search", [True, False])
def test_ten_revisions_keep_comparison_tasks_and_allow_method_switches(succeeds, configured_search):
    class Observed(BatchTrials):
        def run(self, candidate, **kwargs):
            result = super().run(candidate, **kwargs)
            data = copy.deepcopy(dict(result.diagnostics))
            for row in data["examples"]:
                row.update(
                    public_input={"text": "frozen"},
                    output=1.0 if succeeds and candidate["a"] == "10" else 0.0,
                )
            return replace(result, diagnostics=data)

    runner = Observed(lambda c, t: 0.0 if c["a"] == "seed" else 1.0)

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        tools["select_strategy"]({"strategy_id": choice_id("gepa"), "reason": "Initial reflection"})
        step = tools["begin_iteration"]({})
        diagnosis = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Wrong output",
                "hypothesis": "Instruction needs revision",
                "proposed_change": "Change authorized component",
                "validation_plan": "Paired check",
            }
        )["diagnosis_id"]
        tools["record_repair_checks"](
            {
                "diagnosis_id": diagnosis,
                "checks": [
                    {
                        "evidence_id": step["evidence"]["evidence_ids"][0],
                        "kind": "repair",
                        "path": ["output"],
                        "expected": 1,
                    }
                ],
            }
        )
        source = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": {"a": "0", "b": "seed"},
                "diagnosis_id": diagnosis,
                "rationale": "Initial attempt",
            }
        )["candidate_id"]
        assert tools["evaluate_candidate"]({"candidate_id": source})["status"] == "repair_required"
        for attempt in range(1, 11):
            method = "meta-harness" if attempt % 2 else "gepa"
            assert tools["select_strategy"](
                {
                    "strategy_id": choice_id(method),
                    "reason": "Try another repair strategy",
                }
            )["active_strategy_id"] == choice_id(method)
            source = tools["revise_candidate"](
                {
                    "candidate_id": source,
                    "files": {"a": str(attempt), "b": "seed"},
                    "rationale": "Use measured failure without reducing the promises",
                }
            )["candidate_id"]
            result = tools["evaluate_candidate"]({"candidate_id": source})
            expected = "released" if succeeds else "rejected"
            assert result["hebe_acceptance"]["status"] == (
                expected if attempt == 10 else "repair_required"
            )
        assert tools["begin_iteration"]({})["reason"] == "max_iterations"

    from alphahebe.optimization.lifecycle.revisions import RevisionSearchConfig

    options = (
        {"search_config": RevisionSearchConfig("repair-until-pass", 10)}
        if configured_search
        else {"max_repair_attempts": 10}
    )
    result = AgentWorkflowOptimizer(
        method="auto",
        session=Session(script),
        artifact_adapter=Components(),
        objective="Exercise ten same-chain repairs",
        **options,
        termination_mode="controller",
        gepa_config=GEPASearchConfig(
            ("t0", "t1", "t2", "t3"),
            ("held",),
            2,
            module_selector="all",
            use_merge=False,
            max_iterations=1,
            preservation_batch_size=2,
        ),
    ).optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(40), run_trial=runner)
    record = result.search_record
    assert len(record["iterations"]) == 1
    assert record["selected"] == ("candidate-0011" if succeeds else "baseline")
    compared = [m for m in record["measurements"] if m["phase"] == "paired_comparison"]
    assert len(compared) == 11
    assert len({digest(m["batch"]) for m in compared}) == 1
    audits = [
        r["preservation_audit"]["example_ids"]
        for name, r in record["candidates"].items()
        if name != "baseline"
    ]
    assert len({tuple(ids) for ids in audits}) == 1
    for attempt in range(1, 11):
        row = record["candidates"][f"candidate-{attempt + 1:04d}"]
        assert row["repair_attempt"] == attempt
        assert row["repair_of"] == f"candidate-{attempt:04d}"
        assert row["parent"] == "baseline"


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
@pytest.mark.parametrize("repair_succeeds", [True, False])
@pytest.mark.parametrize("termination_mode", ["agent", "controller"])
@pytest.mark.parametrize("page_size", [None, 1])
@pytest.mark.parametrize("numeric_output", [False, True])
@pytest.mark.parametrize("switch_method", [False, True])
def test_hebe_requires_fresh_revision_before_method_admission(
    method, repair_succeeds, termination_mode, page_size, numeric_output, switch_method
):
    class Observed(BatchTrials):
        def run(self, candidate, **kwargs):
            result = super().run(candidate, **kwargs)
            data = copy.deepcopy(dict(result.diagnostics))
            for e in data["examples"]:
                e.update(
                    public_input={"text": "frozen"},
                    output=(
                        (1.0 if numeric_output else "fixed")
                        if candidate["a"] == "revised" and repair_succeeds
                        else (0.0 if numeric_output else "wrong")
                    ),
                )
            return replace(result, diagnostics=data)

    runner = Observed(lambda c, t: 0.0 if c["a"] == "seed" else 1.0)
    waiting = []

    def script(tools):
        if waiting:
            finish_revision(tools, waiting.pop())
            return
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        if method == "meta-harness":
            tools["select_strategy"](
                {"strategy_id": choice_id(method), "reason": "Exercise shared gate"}
            )
            step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        else:
            if switch_method:
                tools["select_strategy"](
                    {"strategy_id": choice_id(method), "reason": "Choose initial method"}
                )
            step = tools["begin_iteration"]({})
        diagnosis = tools["record_diagnosis"](
            {
                "candidate_id": step["parent"],
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Wrong output",
                "hypothesis": "Change the instruction",
                "proposed_change": "Revise allowed component",
                "validation_plan": "Check fresh output",
            }
        )["diagnosis_id"]
        checks = tools["record_repair_checks"](
            {
                "diagnosis_id": diagnosis,
                "checks": [
                    {
                        "evidence_id": step["evidence"]["evidence_ids"][0],
                        "kind": "repair",
                        "path": ["output"],
                        "expected": 1 if numeric_output else "fixed",
                    }
                ],
            }
        )
        assert "checks" in checks
        source = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": {"a": "improved", "b": "seed"},
                "diagnosis_id": diagnosis,
                "rationale": "Try repair",
            }
        )["candidate_id"]
        first = tools["evaluate_candidate"]({"candidate_id": source})
        assert first["status"] == "repair_required"
        assert not first["admission"]["accepted"]
        assert first["admission"]["policy_would_accept"]
        assert tools["begin_iteration"]({})["status"] == "rejected"
        if termination_mode == "agent":
            assert (
                tools["finish"]({"candidate_id": "baseline", "reason": "Bypass"})["status"]
                == "rejected"
            )
        else:
            assert "finish" not in tools
            waiting.append(source)
            return
        finish_revision(tools, source)

    def finish_revision(tools, source):
        if switch_method:
            target = "meta-harness" if method == "gepa" else "gepa"
            switched = tools["select_strategy"](
                {
                    "strategy_id": choice_id(target),
                    "reason": "Use another method for the measured repair",
                }
            )
            assert switched["active_strategy_id"] == choice_id(target)
        revised = tools["revise_candidate"](
            {
                "candidate_id": source,
                "files": {"a": "revised", "b": "seed"},
                "rationale": "Address observed failure without case-specific answers",
            }
        )["candidate_id"]
        final = tools["evaluate_candidate"]({"candidate_id": revised})
        assert final["admission"]["accepted"] is repair_succeeds
        assert final["hebe_acceptance"]["status"] == ("released" if repair_succeeds else "rejected")
        assert final["hebe_acceptance"]["unresolved"] is not repair_succeeds
        assert (
            tools["revise_candidate"](
                {
                    "candidate_id": source,
                    "files": {"a": "third", "b": "seed"},
                    "rationale": "Duplicate",
                }
            )["status"]
            == "rejected"
        )
        if termination_mode == "agent":
            if not repair_succeeds:
                assert (
                    tools["finish"]({"candidate_id": revised, "reason": "Bypass"})["status"]
                    == "rejected"
                )
            tools["finish"](
                {
                    "candidate_id": revised if repair_succeeds else "baseline",
                    "reason": "Freshly measured best",
                }
            )
        else:
            exhausted = tools["begin_iteration"]({})
            assert exhausted["reason"] == "max_iterations"

    result = AgentWorkflowOptimizer(
        method="auto" if method == "meta-harness" or switch_method else "gepa",
        session=Session(script),
        artifact_adapter=Components(),
        objective="Test common Hebe acceptance",
        gepa_config=GEPASearchConfig(
            ("train",),
            ("held",),
            1,
            module_selector="all",
            use_merge=False,
            max_iterations=1,
            reflection_evidence_page_size=page_size,
        ),
        max_repair_attempts=1,
        termination_mode=termination_mode,
        controller_session_rollover=termination_mode == "controller",
    ).optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=runner)
    record = result.search_record
    assert len(record["sessions"]) == (2 if termination_mode == "controller" else 1)
    assert record["selected"] == ("candidate-0002" if repair_succeeds else "baseline")
    assert record["candidates"]["candidate-0001"]["status"] == "superseded"
    assert len(record["iterations"]) == 1
    assert len(runner.calls) == (5 if repair_succeeds else 4)
    assert runner.calls[2][1] == runner.calls[3][1]
    if switch_method:
        assert record["candidates"]["candidate-0001"]["strategy_id"] == choice_id(method)
        assert record["candidates"]["candidate-0002"]["strategy_id"] != choice_id(method)
        assert record["iterations"][0]["strategy_id"] != choice_id(method)


@pytest.mark.parametrize("admit", [True, False])
@pytest.mark.parametrize("changed_input", [True, False])
@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_extra_training_audit_detects_losses_without_changing_admission(
    admit, changed_input, method
):
    class ObservedTrials(BatchTrials):
        def run(self, candidate, **kwargs):
            measured = super().run(candidate, **kwargs)
            details = copy.deepcopy(dict(measured.diagnostics))
            for e, value in zip(details["examples"], details["scores"], strict=True):
                e.update(
                    public_input={
                        "text": "changed"
                        if changed_input and candidate["a"] == "improved"
                        else "frozen"
                    },
                    agreement=value,
                    output="new" if candidate["a"] == "improved" else "old",
                    reason="actual execution reason",
                )
            return replace(measured, diagnostics=details)

    chosen = []

    def scoring(candidate, task):
        changed = candidate["a"] == "improved"
        if task == "held":
            return float(changed if admit else not changed)
        if not chosen:
            chosen.append(task)
        if task == chosen[0]:
            return float(changed if admit else not changed)
        return float(not changed)

    runner = ObservedTrials(scoring)

    # Baseline selection does not reference chosen; extra IDs are training-only.
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        if method == "meta-harness":
            tools["select_strategy"](
                {"strategy_id": choice_id(method), "reason": "Test extra audit"}
            )
            step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        else:
            step = tools["begin_iteration"]({})
        assert chosen == [step["batch"][0]]
        name = propose(tools, step)
        result = tools["evaluate_candidate"]({"candidate_id": name})
        assert result["admission"]["accepted"] == (admit or method == "meta-harness")
        audit = result["preservation_audit"]
        assert set(audit["example_ids"]) == {"t0", "t1", "t2"} - set(step["batch"])
        assert audit["counts"]["unverified" if changed_input else "worse"] == 2
        assert audit["correct_to_incorrect"] == (0 if changed_input else 2)
        pair = tools["read_preservation_evidence"]({"candidate_id": name, "occurrence_index": 0})
        assert pair["before"]["output"] == "old"
        assert pair["after"]["output"] == "new"
        assert pair["before"]["target"] == "train-only-target"
        assert (
            tools["read_preservation_evidence"](
                {"candidate_id": "baseline", "occurrence_index": 0}
            )["status"]
            == "rejected"
        )
        state = tools["read_state"]({})
        assert state["preservation_feedback"][name] == audit
        tools["finish"]({"candidate_id": name if admit else "baseline", "reason": "Gate unchanged"})

    result, _ = run(
        script,
        runner=runner,
        config=GEPASearchConfig(
            ("t0", "t1", "t2"), ("held",), 1, use_merge=False, preservation_batch_size=12
        ),
        method="auto" if method == "meta-harness" else "gepa",
    )
    record = result.search_record
    assert len(record["preservation_observations"]["candidate-0001"]) == 2
    assert [m["phase"] for m in record["measurements"]].count("preservation_parent") == 1
    assert runner.trials_used == (6 if admit or method == "meta-harness" else 5)


def test_extra_training_audit_reserves_budget_before_parent_execution():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        assert tools["begin_iteration"]({})["status"] == "budget_exhausted"

    optimizer = AgentWorkflowOptimizer(
        method="gepa",
        session=Session(script),
        artifact_adapter=Components(),
        objective="Budget check",
        gepa_config=GEPASearchConfig(("train",), ("held",), 1, preservation_batch_size=12),
    )
    runner = BatchTrials()
    with pytest.raises(RuntimeError, match="finish"):
        optimizer.optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(5), run_trial=runner)
    assert runner.trials_used == 1


def test_extra_audit_does_not_change_native_parent_or_batch_random_draws():
    def collect(size):
        steps = []

        def script(tools):
            tools["evaluate_candidate"]({"candidate_id": "baseline"})
            for value in ("improved", "bad"):
                step = tools["begin_iteration"]({})
                steps.append((step["parent"], step["batch"], step["components"]))
                name = propose(tools, step, value)
                tools["evaluate_candidate"]({"candidate_id": name})
            state = tools["read_state"]({})
            best = max(
                (name for name, row in state["candidates"].items() if "score" in row),
                key=lambda name: state["candidates"][name]["score"],
            )
            tools["finish"]({"candidate_id": best, "reason": "Best measured candidate"})

        run(
            script,
            runner=BatchTrials(lambda c, t: 0.5 if t == "held" else float(c["a"] == "improved")),
            config=GEPASearchConfig(
                tuple(f"t{i}" for i in range(6)),
                ("held",),
                1,
                use_merge=False,
                preservation_batch_size=size,
            ),
        )
        return steps

    assert collect(0) == collect(12)


def propose(tools, step, value="improved"):
    parent = step["parent"]
    diagnosis = tools["record_diagnosis"](
        {
            "candidate_id": parent,
            "evidence_ids": step["evidence"]["evidence_ids"],
            "finding": "Observed training failure",
            "hypothesis": "Component can improve",
            "proposed_change": "Update selected component",
            "validation_plan": "Paired batch then selection",
        }
    )
    assert "diagnosis_id" in diagnosis, diagnosis
    files = tools["read_candidate"]({"candidate_id": parent})["files"]
    for component in step["components"]:
        files[component] = value
    result = tools["propose_candidate"](
        {
            "parent_id": parent,
            "files": files,
            "rationale": "Test hypothesis",
            "diagnosis_id": diagnosis["diagnosis_id"],
        }
    )
    assert "candidate_id" in result, result
    return result["candidate_id"]


def run(script, *, runner=None, config=None, journal=None, method="gepa"):
    runner = runner or BatchTrials()
    config = config or GEPASearchConfig(("train",), tuple(map(str, range(6))), 1)
    optimizer = AgentWorkflowOptimizer(
        method=method,
        session=Session(script),
        artifact_adapter=Components(),
        objective="Improve the declared tasks",
        gepa_config=config,
        seed=0,
        journal=journal,
    )
    return optimizer.optimize(
        {"a": "seed", "b": "seed"}, budget=TrialBudget(20), run_trial=runner
    ), runner


def three_steps(tools):
    baseline = tools["evaluate_candidate"]({"candidate_id": "baseline"})
    assert "examples" not in baseline  # Selection labels never enter reflection.
    for component in ("a", "b"):
        step = tools["begin_iteration"]({})
        assert step["parent"] == "baseline"
        assert step["components"] == [component]
        name = propose(tools, step)
        result = tools["evaluate_candidate"]({"candidate_id": name})
        assert result["admission"]["accepted"]
    merge = tools["begin_iteration"]({})
    assert merge["kind"] == "merge"
    assert merge["parents"] == ["candidate-0001", "candidate-0002"]
    result = tools["evaluate_candidate"]({"candidate_id": merge["candidate_id"]})
    assert result["selection_score"] == 1.0
    tools["finish"](
        {"candidate_id": merge["candidate_id"], "reason": "Best measured selection score"}
    )


@pytest.mark.parametrize("admit", [True, False])
def test_repair_acceptance_does_not_change_gepa_gate_or_read_selection(admit):
    class ObservedTrials(BatchTrials):
        def run(self, candidate, **kwargs):
            measured = super().run(candidate, **kwargs)
            details = copy.deepcopy(dict(measured.diagnostics))
            for example in details["examples"]:
                example.update(
                    public_input={"text": "frozen"},
                    output="still-wrong",
                    reason="actual execution reason",
                )
            return replace(measured, diagnostics=details)

    def scoring(candidate, task):
        changed = candidate["a"] == "improved"
        return float(changed if admit else not changed)

    runner = ObservedTrials(scoring)

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_iteration"]({})
        parent = step["parent"]
        d = tools["record_diagnosis"](
            {
                "candidate_id": parent,
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Output wrong",
                "hypothesis": "Can fix output",
                "proposed_change": "Update component",
                "validation_plan": "Expected correct output",
            }
        )["diagnosis_id"]
        tools["record_repair_checks"](
            {
                "diagnosis_id": d,
                "checks": [
                    {
                        "evidence_id": step["evidence"]["evidence_ids"][0],
                        "kind": "repair",
                        "path": ["output"],
                        "expected": "fixed",
                    }
                ],
            }
        )
        files = tools["read_candidate"]({"candidate_id": parent})["files"]
        files["a"] = "improved"
        name = tools["propose_candidate"](
            {
                "parent_id": parent,
                "files": files,
                "diagnosis_id": d,
                "rationale": "Test promised fix",
            }
        )["candidate_id"]
        result = tools["evaluate_candidate"]({"candidate_id": name})
        assert result["admission"]["accepted"] == admit
        assert result["repair_acceptance"]["status"] == "unfulfilled"
        assert (
            tools["read_repair_evidence"]({"candidate_id": name, "occurrence_index": 0})["example"][
                "task_id"
            ]
            == "train"
        )
        assert (
            tools["read_repair_evidence"]({"candidate_id": "baseline", "occurrence_index": 0})[
                "status"
            ]
            == "rejected"
        )
        assert runner.trials_used == (4 if admit else 3)
        tools["finish"](
            {"candidate_id": name if admit else "baseline", "reason": "Native gate unchanged"}
        )

    result, _ = run(
        script, runner=runner, config=GEPASearchConfig(("train",), ("held",), 1, use_merge=False)
    )
    retained = result.search_record["repair_observations"]["candidate-0001"]
    assert {e["task_id"] for e in retained} == {"train"}


def test_iteration_limit_stops_before_another_measurement():
    runner = BatchTrials()

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_iteration"]({})
        name = propose(tools, step)
        tools["evaluate_candidate"]({"candidate_id": name})
        used = runner.trials_used
        assert tools["begin_iteration"]({}) == {
            "status": "budget_exhausted",
            "reason": "max_iterations",
        }
        assert runner.trials_used == used
        tools["finish"]({"candidate_id": name, "reason": "Iteration cap reached"})

    run(
        script,
        runner=runner,
        config=GEPASearchConfig(("train",), tuple(map(str, range(6))), 1, max_iterations=1),
    )


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_human_rationale_reaches_diagnosis_but_not_selection_or_candidate(method):
    note = "SYNTHETIC-HUMAN-NOTE: compare completeness, not verbosity."

    class AnnotatedTrials(BatchTrials):
        def run(self, candidate, **kwargs):
            assert note not in str(candidate)
            result = super().run(candidate, **kwargs)
            for example in result.diagnostics["examples"]:
                example["human_rationale"] = training_rationale(
                    {"explanation": note},
                    field="explanation",
                    source="synthetic:v1",
                    record_id=example["task_id"],
                )
            return result

    def script(tools):
        baseline = tools["evaluate_candidate"]({"candidate_id": "baseline"})
        assert note not in str(baseline)
        tools["select_strategy"](
            {"strategy_id": choice_id(method), "reason": "Test annotation transport"}
        )
        step = (
            tools["begin_iteration"]({})
            if method == "gepa"
            else tools["begin_parent_iteration"]({"parent_id": "baseline"})
        )
        annotation = step["evidence"]["examples"][0]["human_rationale"]
        assert annotation["text"] == note
        assert annotation["record_id"] == "train"
        evidence = tools["read_evidence"]({"candidate_id": step["parent"]})
        assert note in str(evidence)
        candidate = propose(tools, step)
        measured = tools["evaluate_candidate"]({"candidate_id": candidate})
        assert measured["admission"]["accepted"]
        tools["finish"]({"candidate_id": candidate, "reason": "Measured candidate"})

    result = AgentWorkflowOptimizer(
        method="auto",
        session=Session(script),
        artifact_adapter=Components(),
        objective="Test training annotation isolation",
        gepa_config=GEPASearchConfig(("train",), tuple(map(str, range(6))), 1),
    ).optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(20), run_trial=AnnotatedTrials())
    for measurement in result.search_record["measurements"]:
        if measurement["batch"]["split"] == "selection":
            assert note not in str(measurement["feedback"])


def test_resume_rejects_changed_ordered_scores_even_when_mean_matches(tmp_path):
    path = tmp_path / "session.json"
    run(three_steps, journal=SearchJournal(path, {}))
    replay, _ = run(
        lambda tools: pytest.fail("Session must not rerun"),
        journal=SearchJournal(path, {}, resume=True),
    )
    assert replay.candidate_config == {"a": "improved", "b": "improved"}

    def swapped(candidate, task):
        if task != "train" and candidate == {"a": "improved", "b": "seed"}:
            return 1 - score(candidate, task)
        return score(candidate, task)

    with pytest.raises(ValueError, match="changed during replay"):
        run(
            lambda tools: pytest.fail("Session must not rerun"),
            runner=BatchTrials(swapped),
            journal=SearchJournal(path, {}, resume=True),
        )


def test_real_controller_executes_batches_then_separate_promotion():
    from alphahebe.artifacts import ArtifactVersion
    from alphahebe.optimization.evidence import ExecutionEvidence
    from alphahebe.optimization.lifecycle import WorkflowOptimizationController
    from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector

    class Adapter(Components):
        def __init__(self):
            self.configs = {"seed": {"a": "seed", "b": "seed"}}

        def read_config(self, version):
            return self.configs[version.artifact_ref]

        def validate_candidate(self, incumbent, candidate, policy):
            assert set(incumbent) == set(candidate)

        def materialize_workflow(self, parent, candidate, candidate_id):
            self.configs[candidate_id] = candidate
            return ArtifactVersion(candidate_id, parent.version_id, candidate_id, digest(candidate))

    adapter, calls = Adapter(), []

    class Leaf:
        def __init__(self, task):
            self.task = task

        def collect(self, version, label, **kwargs):
            calls.append((self.task, label))
            return ExecutionEvidence(
                label,
                "complete",
                artifact_digest=version.artifact_digest,
                score=score(adapter.read_config(version), self.task),
            )

    config = GEPASearchConfig(("train",), tuple(map(str, range(6))), 1)
    batches = TaskBatchCollector(
        {
            split: {
                t: (Leaf(t), lambda ev: {"input": "public", "target": "authorized"}) for t in ids
            }
            for split, ids in (("train", config.train_ids), ("selection", config.selection_ids))
        },
        identity={"fixture": "controller"},
    )
    method = AgentWorkflowOptimizer(
        method="gepa",
        session=Session(three_steps),
        artifact_adapter=adapter,
        objective="Improve constructed tasks",
        gepa_config=config,
        feedback=batches.feedback,
        feedback_identity=batches.identity,
        seed=0,
    )
    result = WorkflowOptimizationController(
        method,
        adapter,
        budget=TrialBudget(20),
        mutation_policy=None,
        search_collector=batches,
        promotion_collector=Leaf("0"),
    ).run(ArtifactVersion("seed", None, "seed", digest(adapter.configs["seed"])))
    assert result.promoted, result.to_record()
    assert calls[-2:] == [("0", "incumbent"), ("0", "candidate")]
    assert result.proposal.search_record["accepted"][-1] == "candidate-0003"


def test_reflection_sibling_merge_and_separate_selection():
    result, trials = run(three_steps)
    assert result.candidate_config == {"a": "improved", "b": "improved"}
    assert result.mutation_record["parents"] == ["candidate-0001", "candidate-0002"]
    assert len(trials.calls) == 9  # baseline + 2 * (parent, child, selection) + merge pair/full
    assert [m["phase"] for m in result.search_record["measurements"]].count("reflection") == 2
    assert len(result.search_record["iterations"][-1]["batch"]) == 5


@pytest.mark.parametrize(
    "direction,offset",
    [("maximize", 0.0), ("maximize", -0.5), ("maximize", -1.0), ("minimize", 1.0)],
)
def test_merge_accepts_zero_signed_and_minimization_objectives(direction, offset):
    from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig

    def measured(candidate, task):
        value = score(candidate, task)
        return offset - value if direction == "minimize" else offset + value

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        for _ in ("a", "b"):
            step = tools["begin_iteration"]({})
            assert step["parent"] == "baseline"
            name = propose(tools, step)
            assert tools["evaluate_candidate"]({"candidate_id": name})["admission"]["accepted"]
        merge = tools["begin_iteration"]({})
        assert merge.get("kind") == "merge", merge
        name = merge["candidate_id"]
        result = tools["evaluate_candidate"]({"candidate_id": name})
        assert result["selection_score"] == measured({"a": "improved", "b": "improved"}, "0")
        tools["finish"]({"candidate_id": name, "reason": "Best measured objective"})

    result = AgentWorkflowOptimizer(
        method="gepa",
        session=Session(script),
        artifact_adapter=Components(),
        objective="Merge complementary measured candidates",
        seed=0,
        gepa_config=GEPASearchConfig(("train",), tuple(map(str, range(6))), 1),
        scoring_config=ScoringConfig(quality_direction=direction),
    ).optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(20), run_trial=BatchTrials(measured))
    assert result.candidate_config == {"a": "improved", "b": "improved"}


def test_minibatch_improvement_admitted_despite_lower_full_score():
    def lower_global(candidate, task):
        if task == "train":
            return 0.2 if candidate["a"] == "improved" else 0.1
        return 0.4 if candidate["a"] == "improved" else 0.5

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        name = propose(tools, tools["begin_iteration"]({}))
        result = tools["evaluate_candidate"]({"candidate_id": name})
        assert result["admission"]["accepted"] and result["selection_score"] == pytest.approx(0.4)
        tools["finish"]({"candidate_id": "baseline", "reason": "Full selection prefers baseline"})

    result, _ = run(script, runner=BatchTrials(lower_global))
    assert result.search_record["accepted"] == ["baseline", "candidate-0001"]


def test_tied_reflection_is_rejected_without_full_selection():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        name = propose(tools, tools["begin_iteration"]({}), "different-but-tied")
        result = tools["evaluate_candidate"]({"candidate_id": name})
        assert result["status"] == "rejected"
        tools["finish"]({"candidate_id": "baseline", "reason": "No accepted improvement"})

    _, trials = run(script)
    assert len(trials.calls) == 3
    assert [x[1].split for x in trials.calls] == ["selection", "train", "train"]


def test_padded_batch_is_executed_in_order_for_parent_and_child():
    config = GEPASearchConfig(("train",), ("0",), 3, use_merge=False)

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_iteration"]({})
        assert step["batch"] == ["train", "train", "train"]
        name = propose(tools, step)
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["finish"]({"candidate_id": name, "reason": "Measured improvement"})

    _, trials = run(script, config=config)
    assert trials.calls[1][1] == trials.calls[2][1]
    assert len(trials.calls[1][1].example_ids) == 3


def test_unknown_evidence_and_duplicate_steps_rejected():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_iteration"]({})
        assert tools["begin_iteration"]({})["status"] == "rejected"
        assert (
            tools["record_diagnosis"](
                {
                    "candidate_id": "baseline",
                    "evidence_ids": ["invented-ref"],
                    "finding": "x",
                    "hypothesis": "x",
                    "proposed_change": "x",
                    "validation_plan": "x",
                }
            )["status"]
            == "rejected"
        )
        name = propose(tools, step)
        tools["evaluate_candidate"]({"candidate_id": name})
        assert tools["evaluate_candidate"]({"candidate_id": name})["status"] == "rejected"
        tools["finish"]({"candidate_id": name, "reason": "Measured tie with baseline on selection"})

    run(script)


def test_perfect_batch_above_threshold_skips_proposal_and_retains_baseline():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        assert tools["begin_iteration"]({})["status"] == "perfect_batch"
        assert "selected" in tools["finish"](
            {"candidate_id": "baseline", "reason": "Perfect batch"}
        )

    config = GEPASearchConfig(("train",), ("0",), 1, perfect_score=1, skip_perfect_score=True)
    result, trials = run(script, config=config, runner=BatchTrials(lambda c, t: 2))
    assert result.candidate_config == {"a": "seed", "b": "seed"}
    assert len(trials.calls) == 2


@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_mismatched_training_examples_fail_closed(missing):
    class IncompleteTrials(BatchTrials):
        def run(self, candidate, **kwargs):
            trial = super().run(candidate, **kwargs)
            fields = dict(trial.diagnostics)
            if missing:
                fields.pop("examples")
            else:
                fields["examples"] = [{"task_id": "wrong-task"}]
            return replace(trial, diagnostics=fields)

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        tools["begin_iteration"]({})

    with pytest.raises(ValueError, match="ordered per-example training evidence"):
        run(script, runner=IncompleteTrials())


def test_component_scope_and_auto_method_switching_preserve_population():
    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        tools["select_strategy"]({"strategy_id": choice_id("gepa"), "reason": "Reflect first"})
        step = tools["begin_iteration"]({})
        diagnosis = tools["record_diagnosis"](
            {
                "candidate_id": step["parent"],
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "training failure",
                "hypothesis": "repair a",
                "proposed_change": "a",
                "validation_plan": "paired evaluation",
            }
        )["diagnosis_id"]
        invalid = tools["propose_candidate"](
            {
                "parent_id": step["parent"],
                "files": {"a": "seed", "b": "improved"},
                "rationale": "wrong component",
                "diagnosis_id": diagnosis,
            }
        )
        assert "unselected component" in invalid["error"]
        assert (
            tools["select_strategy"](
                {"strategy_id": choice_id("meta-harness"), "reason": "too early"}
            )["status"]
            == "rejected"
        )
        name = propose(tools, step)
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["select_strategy"](
            {"strategy_id": choice_id("meta-harness"), "reason": "Explore both components"}
        )
        assert tools["begin_iteration"]({})["status"] == "rejected"
        step = tools["begin_parent_iteration"]({"parent_id": name})
        assert step["parent"] == name
        assert step["components"] == ["a", "b"]
        name = propose(tools, step)
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["finish"]({"candidate_id": name, "reason": "Best measured result"})

    result = AgentWorkflowOptimizer(
        method="auto",
        session=Session(script),
        artifact_adapter=Components(),
        objective="Improve",
        gepa_config=GEPASearchConfig(("train",), tuple(map(str, range(6))), 1),
        seed=0,
    ).optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(20), run_trial=BatchTrials())
    assert result.candidate_config == {"a": "improved", "b": "improved"}


def test_matches_pinned_native_engine_with_canonical_merge_identities():
    from gepa import optimize
    from gepa.core.adapter import EvaluationBatch

    class Loader:
        def __init__(self, ids):
            self.ids = ids

        def all_ids(self):
            return self.ids

        def fetch(self, ids):
            return list(ids)

        def __len__(self):
            return len(self.ids)

    class Adapter:
        propose_new_texts = None

        def __init__(self):
            self.calls = []

        def evaluate(self, batch, candidate, capture_traces=False):
            named = {"a" if key == 0 else "b": value for key, value in candidate.items()}
            tasks = [str(task) for task in batch]
            self.calls.append((named, tuple(tasks)))
            return EvaluationBatch(
                outputs=list(batch),
                scores=[score(named, task) for task in tasks],
                trajectories=list(batch) if capture_traces else None,
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {
                component: [{"feedback": "constructed public training task"}]
                for component in components_to_update
            }

    adapter = Adapter()
    # The boundary uses dense integer component/task identities so the pinned
    # helper's set iteration cannot change with the Python process hash seed.
    native = optimize(
        seed_candidate={0: "seed", 1: "seed"},
        trainset=Loader(["train"]),
        valset=Loader(list(range(6))),
        adapter=adapter,
        custom_candidate_proposer=lambda candidate, data, components: {
            k: "improved" for k in components
        },
        reflection_minibatch_size=1,
        use_merge=True,
        skip_perfect_score=False,
        seed=0,
        stop_callbacks=lambda state: len(state.program_candidates) >= 4,
        max_metric_calls=100,
    )
    aligned, trials = run(three_steps)
    assert {"a" if key == 0 else "b": value for key, value in native.best_candidate.items()} == (
        aligned.candidate_config
    )
    assert adapter.calls == [
        (candidate, batch.example_ids) for candidate, batch, *_ in trials.calls
    ]
    assert native.parents[-1] == [1, 2]


@pytest.mark.parametrize("field", ["scores", "evidence_ids", "batch"])
@pytest.mark.parametrize("in_place", [False, True])
def test_projection_cannot_replace_authoritative_observations(field, in_place):
    def projection(trial):
        data = trial.diagnostics if in_place else copy.deepcopy(dict(trial.diagnostics))
        if field == "batch":
            data[field]["example_ids"] = ("wrong",)
        else:
            data[field].reverse()
        return data

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_iteration"]({})
        name = propose(tools, step)
        tools["evaluate_candidate"]({"candidate_id": name})

    with pytest.raises(ValueError, match="batch|Batch"):
        AgentWorkflowOptimizer(
            method="gepa",
            session=Session(script),
            artifact_adapter=Components(),
            objective="Audit projection integrity",
            feedback=projection,
            feedback_identity={"fixture": "bad projection"},
            gepa_config=GEPASearchConfig(("train",), tuple(map(str, range(6))), 1),
            seed=0,
        ).optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(10), run_trial=BatchTrials())
