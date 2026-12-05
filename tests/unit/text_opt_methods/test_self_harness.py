"""Unit tests for Self-Harness prompt hooks, unwrapping, multi-round memory, and merging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter
from alphahebe.artifacts.structured import StructuredMutationPolicy
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence, SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts.trials import TrialBudget
from alphahebe.optimization.lifecycle.controller import _MeteredSearchTrials
from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector
from alphahebe.optimization.methods.text.self_harness import (
    PROMPT,
    PROMPT_HOOKS,
    SelfHarnessOptimizer,
    SelfHarnessPromptProposer,
    compile_hook_state,
    extract_hook_state_from_python,
    initial_hook_state,
    merge_compatible_hooks,
    render_hook_surface_python,
    unwrap_nested_prompt_hooks,
)
from alphahebe.runs import RunRepository
from alphahebe.runs.search_journal import SearchJournal


def _two_split_gate(*, baseline_result, candidate_result, expected_repeats):
    splits = {}
    dropped = []
    improved = []
    for split in ("train", "heldout"):
        base_reps = baseline_result["splits"][split]
        cand_reps = candidate_result["splits"][split]
        assert len(base_reps) == len(cand_reps) == expected_repeats
        base_avg = sum(r["passed"] / r["total"] for r in base_reps) / expected_repeats
        cand_avg = sum(r["passed"] / r["total"] for r in cand_reps) / expected_repeats
        delta = cand_avg - base_avg
        status = "improved" if delta > 0 else ("dropped" if delta < 0 else "unchanged")
        if status == "dropped":
            dropped.append(split)
        elif status == "improved":
            improved.append(split)
        splits[split] = {
            "baseline_average_pass_rate": base_avg,
            "candidate_average_pass_rate": cand_avg,
            "delta": delta,
            "status": status,
        }
    accepted = not dropped and bool(improved)
    return {
        "accepted": accepted,
        "decision": "accepted" if accepted else "rejected",
        "reason": (
            f"accepted: improved {', '.join(improved)}"
            if accepted
            else (f"rejected: dropped {', '.join(dropped)}" if dropped else "rejected: no drop")
        ),
        "splits": splits,
    }


def _seed_config(prompt: str = "Solve the issue cleanly.") -> dict:
    return {"name": "opencode", "version": "1", "config": {"system_prompt": prompt}}


def _make_score_collector(adapter, score_fn):
    class Leaf:
        def __init__(self, tid: str):
            self.tid = tid
            self.calls = 0

        def collect(self, version, candidate_id, **_kwargs):
            self.calls += 1
            cfg = adapter.read_config(version)
            prompt = cfg["config"]["system_prompt"]
            score = float(score_fn(prompt, self.tid))
            return ExecutionEvidence(
                candidate_id=candidate_id,
                status="complete",
                artifact_digest=version.artifact_digest,
                execution_digest=f"exec-{self.tid}-{candidate_id}-{self.calls}",
                evaluator_digest=f"eval-{self.tid}",
                score=score,
                rewards=(score,),
                trajectory_refs=(f"leaf://{self.tid}/{self.calls}",),
                cost=ExecutionCost(),
            )

    return Leaf


def test_hooks_h0_identity_ast_safety_unwrapping_and_merge():
    base = "Solve the issue in the local repository."
    h0 = initial_hook_state(base)
    assert compile_hook_state(h0) == base
    py_src = render_hook_surface_python(h0)
    assert extract_hook_state_from_python(py_src) == h0

    # Non-literal / executable code must be rejected by AST validation.
    with pytest.raises(ValueError, match="literal"):
        extract_hook_state_from_python(
            "def build_system_prompt():\n    return __import__('os').getcwd()\n",
            allowed_hooks=("build_system_prompt",),
        )

    # Nested Python def inside JSON candidate_values is cleanly unwrapped for any prompt hook.
    nested = json.dumps(
        {
            "proposals": [
                {
                    "proposal_id": "nested_test",
                    "candidate_values": {
                        "execution_instruction": (
                            "def build_execution_instruction():\n"
                            "    return 'Commit an edit within 10 steps.'"
                        )
                    },
                }
            ]
        }
    )
    unwrapped = json.loads(unwrap_nested_prompt_hooks(nested))
    assert (
        unwrapped["proposals"][0]["candidate_values"]["execution_instruction"]
        == "Commit an edit within 10 steps."
    )

    # Compatible disjoint hook merges combine cleanly; same-hook edits do not merge.
    h1 = {**h0, "build_execution_instruction": "Edit early."}
    h2 = {**h0, "build_verification_instruction": "Check syntax."}
    merged = merge_compatible_hooks(h0, [((0.8, 0.7), h1, "c1"), ((0.7, 0.7), h2, "c2")])
    assert merged is not None
    merged_hooks, labels = merged
    assert labels == ["c1", "c2"]
    assert merged_hooks["build_execution_instruction"] == "Edit early."
    assert merged_hooks["build_verification_instruction"] == "Check syntax."
    assert merge_compatible_hooks(h0, [((0.8, 0.7), h1, "c1"), ((0.7, 0.7), h1, "c2")]) is None


def test_multi_round_memory_global_dedup_and_no_selection_leakage(tmp_path):
    repo = RunRepository(tmp_path / "history")
    repo.create_run("r1", {"test": True})
    adapter = ConfigurationArtifactAdapter(
        repo,
        "r1",
        policy=StructuredMutationPolicy(frozenset({PROMPT})),
        method_id="self_harness",
    )
    incumbent_v = adapter.seed(_seed_config("BASE"))
    incumbent = adapter.read_config(incumbent_v)

    def score_fn(prompt: str, tid: str) -> float:
        if "GOOD_FIX" in prompt:
            return 1.0
        if "BAD_FIX" in prompt:
            return 0.0
        return 1.0 if tid == "train_pass" else 0.0

    leaf_cls = _make_score_collector(adapter, score_fn)
    leaves = {
        "train": {
            tid: (leaf_cls(tid), lambda _ev: {"timed_out": True, "empty_patch": False})
            for tid in ("train_pass", "train_fail")
        },
        "selection": {
            "SECRET_SELECTION_TASK": (
                leaf_cls("SECRET_SELECTION_TASK"),
                lambda _ev: (_ for _ in ()).throw(AssertionError("selection projected")),
            )
        },
    }
    batches = TaskBatchCollector(leaves, identity={"run": "r1"})

    seen_observations: list[str] = []

    class TwoRoundProposer:
        identity = {"mock": "two-round"}

        def propose(self, *, iteration, hooks, prior_observations_text="", **_kwargs):
            seen_observations.append(prior_observations_text)
            assert "SECRET_SELECTION_TASK" not in prior_observations_text
            if iteration == 1:
                bad_hooks = {**hooks, "build_execution_instruction": "BAD_FIX"}
                return [
                    {
                        "proposal_id": "bad_idea",
                        "exact_hook": "build_execution_instruction",
                        "mechanism": "Bad idea that drops train",
                        "hooks": bad_hooks,
                        "system_prompt": compile_hook_state(bad_hooks),
                    },
                    {"declined": True, "proposal_id": "skip_slot_2"},
                ]
            # Round 2 returns duplicate of round-1 bad_idea plus a valid new winner.
            bad_hooks = {**hooks, "build_execution_instruction": "BAD_FIX"}
            good_hooks = {**hooks, "build_verification_instruction": "GOOD_FIX"}
            return [
                {
                    "proposal_id": "bad_idea_repeat",
                    "exact_hook": "build_execution_instruction",
                    "mechanism": "Repeated bad idea",
                    "hooks": bad_hooks,
                    "system_prompt": compile_hook_state(bad_hooks),
                },
                {
                    "proposal_id": "good_idea",
                    "exact_hook": "build_verification_instruction",
                    "mechanism": "Targeted verification fix",
                    "hooks": good_hooks,
                    "system_prompt": compile_hook_state(good_hooks),
                },
            ]

    budget = TrialBudget(40)
    trials = _MeteredSearchTrials(
        incumbent_version=incumbent_v,
        incumbent_config=incumbent,
        adapter=adapter,
        search_collector=batches,
        budget=budget,
        mutation_policy=adapter.policy,
        repository=repo,
        run_id="r1",
    )
    opt = SelfHarnessOptimizer(
        artifact_adapter=adapter,
        proposer=TwoRoundProposer(),
        acceptance_gate=_two_split_gate,
        feedback=batches.feedback,
        train_ids=["train_pass", "train_fail"],
        selection_ids=["SECRET_SELECTION_TASK"],
        rounds=2,
        candidates_per_round=2,
        repeats=2,
        enable_merge=False,
    )
    result = opt.optimize(incumbent, budget=budget, run_trial=trials)

    assert seen_observations[0] == ""
    assert "bad_idea" in seen_observations[1]
    assert "rejected" in seen_observations[1]
    assert "train_timeouts=" in seen_observations[1]
    assert "GOOD_FIX" in result.candidate_config["config"]["system_prompt"]
    statuses = [row["status"] for row in result.search_record["observations"]]
    assert statuses == ["rejected", "declined", "duplicate", "accepted"]


def test_compatible_multi_hook_merge_promotes_and_replays_from_journals(tmp_path):
    def run_once(*, resume: bool, diag_calls: list[int], prop_calls: list[int]):
        repo = RunRepository(tmp_path / "history")
        adapter = ConfigurationArtifactAdapter(
            repo,
            "r1",
            policy=StructuredMutationPolicy(frozenset({PROMPT})),
            method_id="self_harness",
        )
        if not resume:
            repo.create_run("r1", {"test": True})
            incumbent_v = adapter.seed(_seed_config("BASE"))
            (tmp_path / "ver.txt").write_text(incumbent_v.version_id)
        else:
            incumbent_v = repo.get_version((tmp_path / "ver.txt").read_text().strip())
        incumbent = adapter.read_config(incumbent_v)

        def score_fn(prompt: str, tid: str) -> float:
            if "HOOK_A" in prompt and "HOOK_B" in prompt:
                return 1.0
            if "HOOK_A" in prompt and tid == "t1":
                return 1.0
            if "HOOK_B" in prompt and tid == "t2":
                return 1.0
            return 0.0

        leaf_cls = _make_score_collector(adapter, score_fn)
        leaves = {
            "train": {
                "t1": (leaf_cls("t1"), lambda _ev: {"status": "checked"}),
                "t2": (leaf_cls("t2"), lambda _ev: {"status": "checked"}),
            },
            "selection": {"s1": (leaf_cls("s1"), lambda _ev: {})},
        }
        batches = TaskBatchCollector(leaves, identity={"run": "merge"})

        class MergeProposer:
            identity = {"mock": "merge"}

            def propose(self, *, hooks, diagnosis_brief="", **_kwargs):
                prop_calls.append(1)
                assert "Cluster 1" in diagnosis_brief
                ha = {**hooks, "build_execution_instruction": "HOOK_A"}
                hb = {**hooks, "build_verification_instruction": "HOOK_B"}
                return [
                    {
                        "proposal_id": "edit_a",
                        "exact_hook": "build_execution_instruction",
                        "mechanism": "Fixes t1",
                        "hooks": ha,
                        "system_prompt": compile_hook_state(ha),
                    },
                    {
                        "proposal_id": "edit_b",
                        "exact_hook": "build_verification_instruction",
                        "mechanism": "Fixes t2",
                        "hooks": hb,
                        "system_prompt": compile_hook_state(hb),
                    },
                ]

        def diag_builder(iteration, _training):
            diag_calls.append(iteration)
            return {
                "brief": "# Brief\n### Cluster 1: demo\n",
                "stats": {"total": 2, "passed": 0, "failed": 2},
                "cluster_count": 1,
                "fallback_count": 0,
            }

        diag_journal = SearchJournal(tmp_path / "diag.json", {"d": 1}, resume=resume)
        prop_journal = SearchJournal(tmp_path / "prop.json", {"p": 1}, resume=resume)
        budget = TrialBudget(20)
        trials = _MeteredSearchTrials(
            incumbent_version=incumbent_v,
            incumbent_config=incumbent,
            adapter=adapter,
            search_collector=batches,
            budget=budget,
            mutation_policy=adapter.policy,
            repository=repo,
            run_id="r1",
        )
        opt = SelfHarnessOptimizer(
            artifact_adapter=adapter,
            proposer=MergeProposer(),
            acceptance_gate=_two_split_gate,
            feedback=batches.feedback,
            train_ids=["t1", "t2"],
            selection_ids=["s1"],
            rounds=1,
            candidates_per_round=2,
            repeats=1,
            enable_merge=True,
            journal=prop_journal,
            diagnosis_builder=diag_builder,
            diagnosis_journal=diag_journal,
        )
        return opt.optimize(incumbent, budget=budget, run_trial=trials)

    diag_calls: list[int] = []
    prop_calls: list[int] = []
    first = run_once(resume=False, diag_calls=diag_calls, prop_calls=prop_calls)
    assert "HOOK_A" in first.candidate_config["config"]["system_prompt"]
    assert "HOOK_B" in first.candidate_config["config"]["system_prompt"]
    assert first.search_record["selected"] == "round-1-merged-train-r1"
    assert len(diag_calls) == 1 and len(prop_calls) == 1

    # Replay must reuse both diagnosis and proposal journals without invoking either callback.
    second = run_once(resume=True, diag_calls=diag_calls, prop_calls=prop_calls)
    assert second.candidate_config == first.candidate_config
    assert len(diag_calls) == 1 and len(prop_calls) == 1


def test_proposer_adapter_unwraps_nested_hook_and_forwards_observations():
    @dataclass
    class FakeSurface:
        name: str
        kind: str
        target: str
        current_value: str

    @dataclass
    class FakeRequest:
        diagnosis: str
        surfaces: tuple
        route_count: int
        max_slot_attempts: int
        harness_overview: str
        surface_hints: str
        current_eval_observations: str

    captured: dict = {}

    def fake_generate(*, llm, request):
        captured["request"] = request
        raw = llm.invoke([{"role": "user", "content": request.diagnosis}])
        parsed = json.loads(raw)["proposals"][0]
        val = parsed["candidate_values"]["execution_instruction"]
        assert not val.lstrip().startswith("def ")
        new_hooks = initial_hook_state("BASE")
        new_hooks["build_execution_instruction"] = val
        return [
            SimpleNamespace(
                proposal_id="p1",
                title="P1",
                selected_cluster="c1",
                mechanism="Edit early",
                summary="Summary",
                values={"baseline": render_hook_surface_python(new_hooks)},
                metadata={
                    "selection_decision": "eval_candidate",
                    "exact_hook": "execution_instruction",
                },
            )
        ]

    upstream = SimpleNamespace(
        EditableSurface=FakeSurface,
        MultiProposerRequest=FakeRequest,
        generate_multi_proposals=fake_generate,
    )

    class NestedReturningLLM:
        def invoke(self, _messages):
            return json.dumps(
                {
                    "proposals": [
                        {
                            "candidate_values": {
                                "execution_instruction": (
                                    "def build_execution_instruction():\n    return 'Edit fast.'"
                                )
                            }
                        }
                    ]
                }
            )

    proposer = SelfHarnessPromptProposer(
        upstream,
        NestedReturningLLM(),
        identity={"model": "fixture"},
        multi_hook=True,
    )
    proposals = proposer.propose(
        iteration=2,
        system_prompt="BASE",
        training=[],
        candidate_count=1,
        diagnosis_brief="# Diagnosis",
        prior_observations_text="Prior rejected: bad_idea",
    )
    assert captured["request"].current_eval_observations == "Prior rejected: bad_idea"
    assert set(proposals[0]["hooks"]) == set(PROMPT_HOOKS)
    assert proposals[0]["hooks"]["build_execution_instruction"] == "Edit fast."
    assert proposals[0]["system_prompt"] == "BASE\n\nEdit fast."
    assert SearchTrialFeedback.__name__ == "SearchTrialFeedback"


def test_h0_preserves_exact_prompt_bytes():
    prompt = "  Preserve exact whitespace.  "
    assert compile_hook_state(initial_hook_state(prompt)) == prompt


def test_proposer_internal_typeerror_is_not_replayed():
    calls = []

    class BrokenProposer:
        def propose(self, **kwargs):
            calls.append(kwargs)
            raise TypeError("failure after external dispatch")

    optimizer = object.__new__(SelfHarnessOptimizer)
    optimizer.proposer = BrokenProposer()
    optimizer.journal = None
    request = dict(iteration=1, system_prompt="baseline", training=[], candidate_count=1, hooks={})
    with pytest.raises(TypeError, match="after external dispatch"):
        optimizer._call_proposer(request)
    assert calls == [request]


def test_legacy_proposer_is_selected_before_invocation():
    calls = []

    class LegacyProposer:
        def propose(self, *, iteration, system_prompt, training, candidate_count):
            calls.append((iteration, system_prompt, training, candidate_count))
            return []

    optimizer = object.__new__(SelfHarnessOptimizer)
    optimizer.proposer = LegacyProposer()
    optimizer.journal = None
    assert (
        optimizer._call_proposer(
            dict(iteration=1, system_prompt="baseline", training=[], candidate_count=1, hooks={})
        )
        == []
    )
    assert calls == [(1, "baseline", [], 1)]
