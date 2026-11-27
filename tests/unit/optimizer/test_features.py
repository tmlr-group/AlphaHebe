"""Capability combinations, preflight and deterministic search behavior."""

import ast
from copy import deepcopy
from pathlib import Path

import pytest

from alphahebe.optimization.lifecycle.contracts import RevisionSearchConfig, TrialBudget
from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig, BatchToolState
from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig
from alphahebe.optimization.lifecycle.strategies import parse_features
from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig, compile_legacy
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.workflows.fixed.config import PipelineConfigError, parse_pipeline_config
from tests.fixtures.strategy import BatchTrials, Components, Session
from tests.integration.workflows.fixed.test_config import recipe


def config(**search):
    return {
        "mutation": {"component_selection": "all"},
        "search": {"parent_selection": "agent", **search},
    }


def diagnosis(tools, step):
    return tools["record_diagnosis"](
        {
            "candidate_id": step["parent"],
            "evidence_ids": step["evidence"]["evidence_ids"],
            "finding": "A constructed candidate can test the current admission rule.",
            "hypothesis": "The replacement leaves the measured quality unchanged.",
            "proposed_change": "Replace an allowed component.",
            "validation_plan": "Independently execute the frozen paired batch.",
        }
    )["diagnosis_id"]


@pytest.mark.parametrize(
    "admission,accepted", [("strict-improvement", False), ("exploration", True)]
)
def test_agent_parent_epoch_sampler_and_admission_are_independent(admission, accepted):
    pytest.importorskip("gepa")
    features = parse_features(config(batch_sampling="epoch-shuffled", admission=admission))
    runner = BatchTrials(lambda candidate, task: 0.5)

    def script(tools):
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        candidate = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "diagnosis_id": diagnosis(tools, step),
                "files": {"a": "changed", "b": "seed"},
                "rationale": "Test a measured tie",
            }
        )["candidate_id"]
        result = tools["evaluate_candidate"]({"candidate_id": candidate})
        assert result["admission"]["accepted"] is accepted
        assert tools["begin_iteration"]({})["reason"] == "max_iterations"

    result = AgentWorkflowOptimizer(
        features=features,
        batch_config=BatchSearchConfig(("x", "y"), ("held",), 2, max_iterations=1),
        session=Session(script),
        artifact_adapter=Components(),
        objective="Test independent features",
        termination_mode="controller",
    ).optimize({"a": "seed", "b": "seed"}, budget=TrialBudget(6), run_trial=runner)
    assert runner.calls[1][1] == runner.calls[2][1]
    assert runner.trials_used == (4 if accepted else 3)
    assert result.search_record["accepted"] == (
        ["baseline", "candidate-0001"] if accepted else ["baseline"]
    )
    assert result.search_record["selected"] == "baseline"


@pytest.mark.parametrize("method", ["gepa", "meta-harness", "auto"])
def test_legacy_protocol_expands_to_same_explicit_feature_recipe(method):
    old = GEPASearchConfig(("a", "b"), ("held",), 1, use_merge=False)
    features, batch = compile_legacy(method, old)
    data = recipe()
    data["search"] = {"method": method, "batches": {"reflection_size": 1}}
    legacy = parse_pipeline_config(data)
    explicit = deepcopy(data)
    explicit["search"].pop("method")
    explicit["strategies"] = {
        key: value for key, value in features.identity.items() if key != "schema"
    }
    # YAML accepts lists, while direct immutable Python records use tuples.
    import json

    explicit["strategies"] = json.loads(json.dumps(explicit["strategies"]))
    compiled = parse_pipeline_config(explicit)
    assert compiled.identity == legacy.identity
    assert "method" not in compiled.search
    assert batch.train_ids == old.train_ids


@pytest.mark.parametrize(
    "features,message",
    [
        ({"search": {"parent_selection": "agent", "merge": True}}, "coverage"),
        (
            {"search": {"parent_selection": "coverage", "merge": True}},
            "strict-improvement",
        ),
        ({"mutation": {"component_selection": "round_robin"}}, "rotate_cursor"),
        ({"diagnosis": {"evidence_page_size": 0}}, "positive integer"),
        ({"acceptance": {"extra_size": True}}, "nonnegative integer"),
        ({"search": {"admission": "unknown"}}, "admission"),
        ({"choices": [{"id": "a"}, {"id": "a"}]}, "unique"),
        (
            {"choices": [{"id": "a"}, {"id": "b", "search": {"batch_sampling": "epoch-shuffled"}}]},
            "continuity",
        ),
        (
            {"choices": [{"id": "a"}, {"id": "b", "search": {"frontier_reduction": True}}]},
            "continuity",
        ),
    ],
)
def test_invalid_combinations_fail_without_any_runtime(features, message):
    with pytest.raises((ValueError, TypeError), match=message):
        parse_features(features)


def test_disabled_output_checks_remove_grant_and_repair_scoring_is_rejected():
    features = parse_features({"acceptance": {"output_checks": False}})
    owner = AgentWorkflowOptimizer(
        features=features,
        batch_config=BatchSearchConfig(("x",), ("held",)),
        session=None,
        artifact_adapter=Components(),
        objective="No output checks",
    )
    state = BatchToolState(owner, {"a": "seed", "b": "seed"}, TrialBudget(5), BatchTrials())
    assert "record_repair_checks" not in {tool.name for tool in state.tools()}
    with pytest.raises(ValueError, match="output_checks"):
        AgentWorkflowOptimizer(
            features=features,
            batch_config=owner.batch_config,
            session=None,
            artifact_adapter=Components(),
            objective="Invalid scoring",
            search_config=RevisionSearchConfig("sequential-repair", 1),
            scoring_config=ScoringConfig(quality_bounds=(0, 1), repair_weight=1),
        )


def test_conflicting_legacy_and_feature_authorities_are_rejected():
    data = recipe()
    data["strategies"] = config()
    data["search"] = {"method": "meta-harness"}
    with pytest.raises(PipelineConfigError, match="conflict"):
        parse_pipeline_config(data)
    with pytest.raises(ValueError, match="conflict"):
        AgentWorkflowOptimizer(
            features=parse_features(config()),
            method="gepa",
            session=None,
            artifact_adapter=Components(),
            objective="Conflicting authorities",
        )


def test_compiled_feature_recipe_is_idempotent_and_identity_changes_with_policy():
    data = recipe()
    data["strategies"] = config()
    parsed = parse_pipeline_config(data)
    assert parse_pipeline_config(parsed.data).identity == parsed.identity
    changed = deepcopy(data)
    changed["strategies"]["search"]["admission"] = "strict-improvement"
    assert parse_pipeline_config(changed).identity != parsed.identity


def test_runtime_modules_have_no_named_method_dispatch():
    root = Path(__file__).parents[3] / "alphahebe" / "optimization"
    forbidden = {"gepa", "meta-harness", "auto"}
    for name in (
        "methods/agent/workflow",
        "lifecycle/selection/workflow",
        "lifecycle/selection/batched",
        "lifecycle/proposal/diagnosis",
        "lifecycle/proposal/mutation",
        "lifecycle/evaluation/workflow",
    ):
        tree = ast.parse((root / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                assert not any(
                    isinstance(item, ast.Constant) and item.value in forbidden
                    for item in (node.left, *node.comparators)
                ), (name, node.lineno)


def test_legacy_facade_reexports_canonical_batch_owner():
    from alphahebe.optimization.methods.agent.gepa import GEPAToolState

    assert GEPAToolState is BatchToolState


def test_unreduced_coverage_can_select_every_equal_task_winner():
    pytest.importorskip("gepa")
    selected = set()
    for seed in range(32):
        owner = AgentWorkflowOptimizer(
            features=parse_features(
                {
                    "search": {"frontier_reduction": False},
                    "choices": [
                        {"id": "explore"},
                        {"id": "coverage", "search": {"parent_selection": "coverage"}},
                    ],
                }
            ),
            batch_config=BatchSearchConfig(("train",), ("held",), 1),
            session=None,
            artifact_adapter=Components(),
            objective="Keep every equal-coverage parent available",
            seed=seed,
        )
        state = BatchToolState(
            owner,
            {"a": "seed", "b": "seed"},
            TrialBudget(20),
            BatchTrials(lambda candidate, task: 0.5),
        )
        tools = {tool.name: tool.handler for tool in state.tools()}
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        tools["select_strategy"]({"strategy_id": "explore", "reason": "Admit a measured tie"})
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        name = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "diagnosis_id": diagnosis(tools, step),
                "files": {"a": "changed", "b": "seed"},
                "rationale": "Measure another artifact",
            }
        )["candidate_id"]
        assert tools["evaluate_candidate"]({"candidate_id": name})["admission"]["accepted"]
        tools["select_strategy"]({"strategy_id": "coverage", "reason": "Sample all task winners"})
        assert tools["read_state"]({})["frontier"]["members"] == ["baseline", name]
        selected.add(tools["begin_iteration"]({})["parent"])
    assert selected == {"baseline", "candidate-0001"}


def test_unreduced_frontier_keeps_equal_winners_available_for_lineage_merge():
    pytest.importorskip("gepa")
    owner = AgentWorkflowOptimizer(
        features=parse_features(
            {
                "search": {"frontier_reduction": False},
                "choices": [
                    {"id": "explore"},
                    {
                        "id": "merge",
                        "search": {
                            "parent_selection": "coverage",
                            "admission": "strict-improvement",
                            "merge": True,
                        },
                    },
                ],
            }
        ),
        batch_config=BatchSearchConfig(("train",), ("held",), 1, merge_val_overlap_floor=1),
        session=None,
        artifact_adapter=Components(),
        objective="Merge equal task winners",
    )

    def measured(candidate, task):
        changed = sum(value == "improved" for value in candidate.values())
        return 0.1 + changed * 0.2 if task == "train" else 1.0 if changed else 0.5

    state = BatchToolState(
        owner, {"a": "seed", "b": "seed"}, TrialBudget(20), BatchTrials(measured)
    )
    tools = {tool.name: tool.handler for tool in state.tools()}
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    tools["select_strategy"]({"strategy_id": "explore", "reason": "Measure complementary siblings"})
    for component in ("a", "b"):
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        files = {"a": "seed", "b": "seed", component: "improved"}
        name = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "diagnosis_id": diagnosis(tools, step),
                "files": files,
                "rationale": "Measure a complementary edit",
            }
        )["candidate_id"]
        assert tools["evaluate_candidate"]({"candidate_id": name})["admission"]["accepted"]
    tools["select_strategy"]({"strategy_id": "merge", "reason": "Merge equal measured winners"})
    merged = state._merge_step()
    assert merged is not None
    assert merged["parents"] == ["candidate-0001", "candidate-0002"]
    assert state.candidates[merged["candidate_id"]] == {"a": "improved", "b": "improved"}
