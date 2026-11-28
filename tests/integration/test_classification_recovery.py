"""Constructed execution receipts: replay restores reports without model calls."""

import copy
import json
from dataclasses import asdict, replace

import pytest

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.bindings.classification_search import (
    LabeledExample,
    RepeatedClassificationTrials,
)
from alphahebe.optimization.lifecycle.continuation import JournaledTrials
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch
from alphahebe.runs.search_journal import SearchJournal


class Adapter:
    candidate_digest = staticmethod(digest)
    files = staticmethod(dict)
    rebuild = staticmethod(lambda parent, files: copy.deepcopy(files))


def runner(root, calls, **kwargs):
    def execute(candidate, public, **request):
        calls.append(request["execution_id"])
        assert set(public) == {"text"}
        return {"prediction": "b", "evidence": {"result": "constructed reply"}}

    return RepeatedClassificationTrials(
        [
            LabeledExample("a", {"text": "one"}, "a", {"rationale": "private"}),
            LabeledExample("b", {"text": "two"}, "b"),
        ],
        classes=("a", "b"),
        execute=execute,
        candidate_digest=digest,
        repeats=2,
        workers=2,
        receipt_directory=root,
        execution_identity=kwargs.pop("execution_identity", {"runtime": "constructed-v1"}),
        **kwargs,
    )


def request(split="train"):
    return dict(
        candidate_id="c", parent_id="parent", timeout_s=1, batch=SearchBatch(split, ("a", "a", "b"))
    )


@pytest.mark.parametrize("split", ["train", "selection"])
def test_restore_keeps_scores_repeats_reports_and_budget_without_execution(tmp_path, split):
    calls = []
    first = runner(tmp_path, calls)
    measured = first.run({}, **request(split))
    expected_reports = copy.deepcopy(first.reports)
    restored = runner(tmp_path, calls)
    observed = restored.reconcile_trial({}, **request(split))
    assert asdict(observed) == asdict(measured)
    assert restored.trials_used == 0 and restored.reports == []
    result = restored.restore_trial({}, feedback=measured, **request(split))
    assert len(calls) == 6
    assert digest(asdict(result)) == digest(asdict(measured))
    assert digest(restored.reports) == digest(expected_reports)
    assert restored.trials_used == 1
    assert ("examples" in result.diagnostics) == (split == "train")


def test_outer_commit_crash_reconciles_complete_owner_receipt(tmp_path):
    calls = []
    owner = runner(tmp_path / "receipts", calls)
    path = tmp_path / "trials.json"
    journal = SearchJournal(path, {"run": "constructed"})

    def crash(*args):
        raise TimeoutError("constructed crash after owner receipt")

    journal._complete_call = crash
    with pytest.raises(TimeoutError):
        JournaledTrials(owner, Adapter(), journal).run({}, **request())
    assert len(calls) == 6
    fresh = runner(tmp_path / "receipts", calls)
    replay = JournaledTrials(
        fresh, Adapter(), SearchJournal(path, {"run": "constructed"}, resume=True)
    )
    result = replay.run({}, **request())
    assert result.score == pytest.approx(1 / 3)
    assert len(calls) == 6 and fresh.trials_used == 1
    assert fresh.reports == owner.reports


def test_uncertain_owner_dispatch_stays_unresolved(tmp_path):
    owner = runner(tmp_path / "receipts", [])
    owner.execute = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("unknown"))
    journal = SearchJournal(tmp_path / "trials.json", {})
    with pytest.raises(TimeoutError):
        JournaledTrials(owner, Adapter(), journal).run({}, **request())
    calls = []
    fresh = runner(tmp_path / "receipts", calls)
    with pytest.raises(RuntimeError, match="unresolved"):
        JournaledTrials(
            fresh, Adapter(), SearchJournal(tmp_path / "trials.json", {}, resume=True)
        ).run({}, **request())
    assert calls == [] and fresh.trials_used == 0 and fresh.reports == []


def test_training_never_silently_reuses_owner_receipts(tmp_path):
    calls = []
    owner = runner(tmp_path, calls)
    owner.run({}, **request())
    with pytest.raises(FileExistsError):
        owner.run({}, **request())
    owner.run({}, **{**request(), "candidate_id": "next"})
    assert len(calls) == 12 and owner.trials_used == 2


def test_bad_feedback_and_duplicate_restore_do_not_consume_budget(tmp_path):
    owner = runner(tmp_path, [])
    feedback = owner.run({}, **request())
    with pytest.raises(ValueError, match="already restored"):
        owner.restore_trial({}, feedback=feedback, **request())
    assert owner.trials_used == 1
    restored = runner(tmp_path, [])
    with pytest.raises(ValueError, match="feedback differs"):
        restored.restore_trial({}, feedback=replace(feedback, score=0), **request())
    assert restored.trials_used == 0 and restored.reports == []
    restored.restore_trial({}, feedback=feedback, **request())
    with pytest.raises(ValueError, match="already restored"):
        restored.restore_trial({}, feedback=feedback, **request())
    assert restored.trials_used == 1


@pytest.mark.parametrize("runtime", [{"runtime": "changed"}, {"runtime": True}])
def test_runtime_identity_changes_fail_before_dispatch(tmp_path, runtime):
    owner = runner(tmp_path, [], execution_identity={"runtime": 1})
    feedback = owner.run({}, **request())
    fresh = runner(tmp_path, [], execution_identity=runtime)
    with pytest.raises(ValueError, match="identity"):
        fresh.restore_trial({}, feedback=feedback, **request())
    assert fresh.trials_used == 0


def test_validly_rehashed_wrong_metric_is_rejected(tmp_path):
    owner = runner(tmp_path, [])
    feedback = owner.run({}, **request())
    path = next(tmp_path.glob("*.json"))
    saved = json.loads(path.read_text())
    saved["state"]["calls"][0]["result"]["report"]["metrics"]["accuracy"] = 1
    write_json(path, {"state": saved["state"], "digest": digest(saved["state"])})
    fresh = runner(tmp_path, [])
    with pytest.raises(ValueError, match="score differs"):
        fresh.restore_trial({}, feedback=feedback, **request())
    assert fresh.trials_used == 0


def test_missing_receipt_and_changed_request_cannot_dispatch(tmp_path):
    owner = runner(tmp_path, [])
    feedback = owner.run({}, **request())
    fresh = runner(tmp_path, [])
    assert fresh.reconcile_trial({}, **{**request(), "parent_id": "different"}) is None
    next(tmp_path.glob("*.json")).unlink()
    with pytest.raises(RuntimeError, match="complete owner receipt"):
        fresh.restore_trial({}, feedback=feedback, **request())
    assert fresh.trials_used == 0


def test_receipt_configuration_is_explicit(tmp_path):
    with pytest.raises(ValueError, match="supplied together"):
        RepeatedClassificationTrials(
            [LabeledExample("a", {}, "a")],
            classes=("a",),
            execute=lambda: None,
            candidate_digest=digest,
            receipt_directory=tmp_path,
        )


def test_default_measurement_does_not_add_receipt_serialization_requirements():
    owner = RepeatedClassificationTrials(
        [LabeledExample("a", object(), "a")],
        classes=("a",),
        execute=lambda *a, **k: {"prediction": "a", "evidence": {}},
        candidate_digest=digest,
        repeats=1,
    )
    feedback = owner.run(
        {}, candidate_id="c", parent_id=None, timeout_s=1, batch=SearchBatch("train", ("a",))
    )
    assert feedback.score == 1 and owner.trials_used == 1


def test_real_optimizer_restores_classification_owner_after_interruption(tmp_path):
    from alphahebe.optimization.lifecycle.contracts import TrialBudget
    from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
    from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer

    calls = []
    owners = []
    path = tmp_path / "method.json"

    class Session:
        identity = {"runtime": "constructed-controller"}

        def __init__(self, interrupted=False):
            self.interrupted = interrupted

        def run(self, prompt, *, system_prompt, skills, tools, on_event):
            tools = {tool.name: tool.handler for tool in tools}
            if self.interrupted:
                tools["evaluate_candidate"]({"candidate_id": "baseline"})
                raise TimeoutError("constructed process interruption")
            assert tools["read_state"]({})["budget"]["trials_used"] == 1
            raise TimeoutError("constructed second interruption after recovery")

    def optimize(session, *, resume):
        measured = runner(tmp_path / "receipts", calls)
        owners.append(measured)

        def execute(candidate, public, **request):
            calls.append(request["execution_id"])
            return {"prediction": "a" if public["text"] == "one" else "b", "evidence": {}}

        measured.execute = execute
        optimizer = AgentWorkflowOptimizer(
            method="gepa",
            session=session,
            artifact_adapter=Adapter(),
            objective="Constructed owner recovery",
            gepa_config=GEPASearchConfig(("a", "b"), ("a", "b"), 1, use_merge=False),
            journal=SearchJournal(path, {"run": "constructed"}, resume=resume),
        )
        proposal = optimizer.optimize(
            {"prompt.txt": "baseline"},
            budget=TrialBudget(10),
            run_trial=measured,
        )
        return proposal, measured

    with pytest.raises(TimeoutError):
        optimize(Session(interrupted=True), resume=False)
    assert len(calls) == 4
    for _ in range(2):
        with pytest.raises(TimeoutError, match="second interruption"):
            optimize(Session(), resume=True)
        assert len(calls) == 4 and owners[-1].trials_used == 1
        assert digest(owners[-1].reports) == digest(owners[0].reports)
