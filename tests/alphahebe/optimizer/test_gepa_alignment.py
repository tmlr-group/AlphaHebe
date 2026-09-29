"""Classic GEPA mechanism checks with explicit constructed task evaluations."""

import copy
from dataclasses import asdict, replace

import pytest

pytest.importorskip("gepa")

from alphahebe._internal.json_file import digest
from alphahebe.evidence import SearchTrialFeedback
from alphahebe.optimizer.contracts import OptimizerSessionResult
from alphahebe.optimizer.gepa import GEPASearchConfig
from alphahebe.optimizer.workflow import AgentWorkflowOptimizer
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.search import TrialBudget


class Components:
    def files(self, candidate):
        return dict(candidate)

    def candidate_digest(self, candidate):
        return digest(candidate)

    def rebuild(self, parent, files):
        assert set(parent) == set(files)
        return dict(files)


def score(candidate, task):
    a, b = candidate["a"] == "improved", candidate["b"] == "improved"
    if task == "train":
        return 0.1 + 0.2 * (a + b)
    if a and b:
        return 1.0
    if a:
        return 1.0 if int(task) < 3 else 0.0
    if b:
        return 0.0 if int(task) < 3 else 1.0
    return 0.5


class BatchTrials:
    def __init__(self, scoring=score):
        self.calls = []
        self.scoring = scoring

    @property
    def trials_used(self):
        return len(self.calls)

    def run(self, candidate, *, candidate_id, parent_id, timeout_s, batch):
        scores = [self.scoring(candidate, task) for task in batch.example_ids]
        self.calls.append((copy.deepcopy(candidate), batch, candidate_id, parent_id))
        return SearchTrialFeedback(
            candidate_id,
            digest(candidate),
            sum(scores) / len(scores),
            diagnostics={
                "batch": asdict(batch),
                "scores": scores,
                "evidence_ids": [f"{candidate_id}/{i}" for i in range(len(scores))],
                "examples": [
                    {"task_id": t, "target": "train-only-target"} for t in batch.example_ids
                ],
            },
        )


class Session:
    identity = {"backend": "constructed-gepa-protocol-test"}

    def __init__(self, script):
        self.script = script

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        assert "begin_iteration" in system_prompt
        self.script({tool.name: tool.handler for tool in tools})
        return OptimizerSessionResult("done", {}, (), self.identity)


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


def run(script, *, runner=None, config=None, journal=None):
    runner = runner or BatchTrials()
    config = config or GEPASearchConfig(("train",), tuple(map(str, range(6))), 1)
    optimizer = AgentWorkflowOptimizer(
        method="gepa",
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
    from alphahebe.control import WorkflowOptimizationController
    from alphahebe.control.batching import TaskBatchCollector
    from alphahebe.evidence import ExecutionEvidence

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
        tools["select_method"]({"method": "gepa", "reason": "Reflect first"})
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
            tools["select_method"]({"method": "meta-harness", "reason": "too early"})["status"]
            == "rejected"
        )
        name = propose(tools, step)
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["select_method"]({"method": "meta-harness", "reason": "Explore both components"})
        assert tools["begin_iteration"]({})["status"] == "rejected"
        step = tools["begin_meta_iteration"]({"parent_id": name})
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


def test_matches_pinned_native_engine_for_mutations_and_merge():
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
            self.calls.append((dict(candidate), tuple(batch)))
            return EvaluationBatch(
                outputs=list(batch),
                scores=[score(candidate, t) for t in batch],
                trajectories=list(batch) if capture_traces else None,
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {
                component: [{"feedback": "constructed public training task"}]
                for component in components_to_update
            }

    adapter = Adapter()
    native = optimize(
        seed_candidate={"a": "seed", "b": "seed"},
        trainset=Loader(["train"]),
        valset=Loader(list(map(str, range(6)))),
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
    assert native.best_candidate == aligned.candidate_config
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
