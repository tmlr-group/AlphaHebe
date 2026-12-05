import hashlib
import json

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.optimization.math_continuation import read_partial_block
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes


def fixture_block(path, artifact="a" * 64, candidate_id="baseline"):
    receipts = []
    result_digests = {}
    for index in range(1, 4):
        evidence = {
            "candidate_id": f"{candidate_id}-solve-{index}",
            "artifact_digest": artifact,
            "status": "failed" if index == 3 else "complete",
            "trajectory_refs": [],
        }
        if index < 3:
            execution = str(index) * 32
            evidence.update(trajectory_refs=["diana://" + execution], evaluator_digest="b" * 64)
            evidence["execution_digest"] = hashlib.sha256(
                canonical_bytes(
                    {
                        "artifact": artifact,
                        "evaluator": evidence["evaluator_digest"],
                        "execution_id": execution,
                    }
                )
            ).hexdigest()
            result_path = path / f"round-{index:03d}" / execution / "result.json"
            result_path.parent.mkdir(parents=True)
            result_path.write_text(json.dumps({"records": [{"score": index}]}))
            result_digests[str(index)] = hashlib.sha256(result_path.read_bytes()).hexdigest()
        receipts.append({"round": index, "evidence": evidence})
    (path / "rounds.json").write_text(json.dumps(receipts))
    return {
        "schema": "alphahebe.math-block-continuation.v1",
        "rounds_digest": digest(receipts),
        "result_digests": result_digests,
        "consumed": 3,
    }, artifact


def test_restore_retains_consumed_failure_without_inventing_a_row(tmp_path):
    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    assert [row["score"] for row in rows] == [1, 2]
    assert [r["evidence"]["status"] for r in receipts] == ["complete", "complete", "failed"]


def test_restore_rejects_changed_receipt_or_result(tmp_path):
    binding, artifact = fixture_block(tmp_path)
    result = next(tmp_path.glob("round-001/*/result.json"))
    result.write_text('{"records": []}')
    with pytest.raises(ValueError, match="result changed"):
        read_partial_block(tmp_path, binding, candidate_id="baseline", artifact_digest=artifact)
    (tmp_path / "rounds.json").write_text("[]")
    with pytest.raises(ValueError, match="receipts changed"):
        read_partial_block(tmp_path, binding, candidate_id="baseline", artifact_digest=artifact)


def test_continuation_replays_new_rounds_without_duplicate_dispatch(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    for row in rows:
        row.update(task_id="fixture", correct=False, predicted=None)
    calls = []

    def solve(index, continuation):
        calls.append(index)
        return {
            "evidence": {
                "candidate_id": f"baseline-solve-{index}",
                "artifact_digest": artifact,
                "status": "complete",
            },
            "result": {
                "records": [
                    {"task_id": "fixture", "score": index, "correct": True, "predicted": str(index)}
                ]
            },
        }

    path = tmp_path / "continuation.json"
    kwargs = dict(
        candidate_id="baseline",
        task_id="fixture",
        artifact_digest=artifact,
        total_rounds=5,
        prior_rows=rows,
        prior_receipts=receipts,
        run_round=solve,
    )
    first = continue_math_rounds(SearchJournal(path, binding), **kwargs)
    assert calls == [4, 5] and len(first["receipts"]) == 5 and len(first["rows"]) == 4
    calls.clear()
    second = continue_math_rounds(SearchJournal(path, binding, resume=True), **kwargs)
    assert calls == [] and second == first


def test_continuation_refuses_to_repeat_pending_new_solve(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    for row in rows:
        row.update(task_id="fixture", correct=False, predicted=None)
    path = tmp_path / "continuation.json"

    def interrupt(index, continuation):
        raise RuntimeError("unknown effect")

    kwargs = dict(
        candidate_id="baseline",
        task_id="fixture",
        artifact_digest=artifact,
        total_rounds=5,
        prior_rows=rows,
        prior_receipts=receipts,
        run_round=interrupt,
    )
    with pytest.raises(RuntimeError, match="unknown effect"):
        continue_math_rounds(SearchJournal(path, binding), **kwargs)
    with pytest.raises(RuntimeError, match="unresolved"):
        continue_math_rounds(SearchJournal(path, binding, resume=True), **kwargs)


def test_failed_new_round_is_consumed_and_never_retried(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    for row in rows:
        row.update(task_id="fixture", correct=False, predicted=None)
    calls = []

    def failed(index, continuation):
        calls.append(index)
        return {
            "evidence": {
                "candidate_id": f"baseline-solve-{index}",
                "artifact_digest": artifact,
                "status": "failed",
            },
            "result": None,
        }

    path = tmp_path / "continuation.json"
    kwargs = dict(
        candidate_id="baseline",
        task_id="fixture",
        artifact_digest=artifact,
        total_rounds=5,
        prior_rows=rows,
        prior_receipts=receipts,
        run_round=failed,
    )
    with pytest.raises(RuntimeError, match="slot remains consumed"):
        continue_math_rounds(SearchJournal(path, binding), **kwargs)
    with pytest.raises(RuntimeError, match="slot remains consumed"):
        continue_math_rounds(SearchJournal(path, binding, resume=True), **kwargs)
    assert calls == [4]


def test_math_report_keeps_failed_slot_without_a_score(tmp_path):
    from types import SimpleNamespace

    from alphahebe.integrations.diana.optimization.math_evolution import math_report

    block = tmp_path / "block" / "continuation-v1"
    block.mkdir(parents=True)
    rows = [
        {"score": 1, "correct": True, "predicted": "one"},
        {"score": 2, "correct": True, "predicted": "two"},
    ]
    receipts = [
        {"round": i, "evidence": {"status": status, "cost": {"wall_seconds": 1}}}
        for i, status in enumerate(["complete", "failed", "complete"], 1)
    ]
    result = {"math_rounds": rows, "round_receipts": receipts}
    (block / "result.json").write_text(json.dumps(result))
    ref = "block/continuation-v1"
    evidence = SimpleNamespace(
        trajectory_refs=(f"diana://{ref}",),
        execution_digest=digest({"block": ref, "result": result}),
    )
    report = math_report(SimpleNamespace(root=tmp_path), {"baseline": evidence}, tmp_path)
    assert report["solves"] == 3
    assert report["curve"][1]["status"] == "failed"
    assert report["curve"][1]["score"] is None and report["curve"][1]["valid"] is None
    assert report["curve"][2]["solve"] == 3


@pytest.mark.parametrize("later,exhausted", [(False, False), (True, False), (True, True)])
def test_math_recovery_links_original_and_replays_without_dispatch(
    tmp_path, monkeypatch, later, exhausted
):
    from alphahebe import ArtifactPayload, ExecutionEvidence, RunRepository
    from alphahebe.integrations.diana.optimization.math_continuation import (
        recover_failed_math_block,
    )
    from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
    from alphahebe.runs.search_journal import SearchJournal
    from tests.unit.control.test_recording import _seed

    private = tmp_path / "private"
    private.mkdir()
    root = private / "search"
    block = root / ("1" * 32)
    block.mkdir(parents=True)
    repository = RunRepository(tmp_path / "history")
    baseline = _seed(repository)
    version = baseline
    if later:
        attempt = repository.record_attempt(
            run_id="run-1", method_id="proposal", status="materialized", idempotency_key="trial"
        )
        version = repository.commit_artifact(
            run_id="run-1",
            attempt_id=attempt.attempt_id,
            payload=ArtifactPayload(
                content=b"trial",
                artifact_kind="prompt",
                provider="fixture",
                media_type="text/plain",
                schema_version="fixture.v1",
                codec="utf8",
                codec_version="1",
            ),
            idempotency_key="trial-version",
        )
    candidate_id = "candidate-2" if later else "baseline"
    partial, artifact = fixture_block(block, version.artifact_digest, candidate_id)
    if exhausted:
        receipts = json.loads((block / "rounds.json").read_text())
        for receipt in receipts:
            receipt["evidence"]["status"] = "failed"
        (block / "rounds.json").write_text(json.dumps(receipts))
        partial.update(rounds_digest=digest(receipts), result_digests={})
    old = {"search": {"implementation": {"code_digest": "a" * 64}}}
    new = {"search": {"implementation": {"code_digest": "b" * 64}}}
    transition = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    wrapper = tmp_path / "podman"
    wrapper.write_text("fixture")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    resource = {
        "schema": "alphahebe.math-podman-safety.v1",
        "old_pids_limit": None,
        "old_limit_evidence": "historical limit unknown; peer containers 2048",
        "new_pids_limit": 1024,
        "init": True,
        "wrapper_sha256": hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        "comparability": "fixture resource limit",
    }
    request = {
        "version": version.version_id,
        "digest": version.artifact_digest,
        "candidate_id": candidate_id,
        "authority": "search",
    }
    journal_path = private / "search-calls.json"
    journal = SearchJournal(journal_path, old)
    if later:
        journal.call({"kind": "prior-search"}, lambda: {"saved": True})
    with pytest.raises(RuntimeError, match="interrupted"):
        journal.call(request, lambda: (_ for _ in ()).throw(RuntimeError("interrupted")))
    method = SearchJournal(private / "method-calls.json", old)
    if later:
        method.call({"kind": "proposal"}, lambda: {"saved": True})
    original = repository.reserve_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope={**old["search"], "authority": "search", "candidate_id": candidate_id},
        idempotency_key="original",
    ).execution
    repository.finish_execution(
        original.execution_id,
        status="failed",
        error=(
            "SearchNoSubmission: All math solve slots failed; no official score"
            if exhausted
            else f"RuntimeError: Math solve 3 failed; receipts: {block}"
        ),
    )
    binding = {
        "schema": "alphahebe.math-recovery.v2" if later else "alphahebe.math-recovery.v1",
        "transition": transition,
        "original_execution_id": original.execution_id,
        "block_id": block.name,
        "partial": partial,
        "resource": resource,
    }
    calls = []

    class Executor:
        identity = new["search"]
        rounds = 3 if exhausted else 5

        def __init__(self):
            self.root = root

        def continue_block(self, payload, **kwargs):
            calls.append("new-rounds")
            return ExecutionEvidence(
                candidate_id,
                "failed" if exhausted else "complete",
                artifact_digest=artifact,
                score=None if exhausted else 1,
                error="Math execution failed (SearchNoSubmission)" if exhausted else None,
            )

    executor = Executor()
    journal = SearchJournal(journal_path, old, resume=True)
    kwargs = dict(
        private=private,
        repository=repository,
        run_id="run-1",
        version=baseline,
        executor=executor,
        journal=journal,
        old_identity=old,
        new_identity=new,
        binding=binding,
    )
    linked = recover_failed_math_block(**kwargs)
    collector = JournalEvidenceCollector(
        None,
        journal,
        repository,
        "run-1",
        "search",
        linked_recovery=linked,
        reconcile_failed_search=exhausted,
    )
    if later:
        assert journal.call({"kind": "prior-search"}, lambda: pytest.fail("replayed")) == {
            "saved": True
        }
    assert collector.collect(version, candidate_id).status == (
        "failed" if exhausted else "complete"
    )
    assert repository.get_execution(original.execution_id).status == "failed"
    assert calls == ["new-rounds"]
    again = recover_failed_math_block(**kwargs)
    assert again == linked and calls == ["new-rounds"]
    wrapper.write_text("changed")
    with pytest.raises(ValueError, match="wrapper changed"):
        recover_failed_math_block(**kwargs)


def test_math_recovery_refuses_to_reset_block_deadline():
    from types import SimpleNamespace

    from alphahebe.integrations.diana.optimization.math_evolution import MathEvolutionExecutor

    executor = SimpleNamespace(envelope=SimpleNamespace(timeout_seconds=60))
    with pytest.raises(ValueError, match="cannot reset a persisted block deadline"):
        MathEvolutionExecutor.continue_block(
            executor, None, candidate_id="baseline", block=None, binding=None, journal=None
        )


def test_math_continuation_refuses_unowned_output_directory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from alphahebe.integrations.diana.optimization import math_continuation
    from alphahebe.integrations.diana.optimization.math_evolution import MathEvolutionExecutor

    block = tmp_path / "original"
    block.mkdir()
    binding = {"fixture": True}
    recovery = tmp_path / digest({"recovery_block": block.name, "binding": binding})[:32]
    recovery.mkdir()
    monkeypatch.setattr(math_continuation, "read_partial_block", lambda *args, **kwargs: ([], []))
    executor = SimpleNamespace(
        envelope=SimpleNamespace(
            timeout_seconds=None,
            configuration={
                "benchmark_config": {"problems": [{"id": "fixture", "path": "fixture"}]}
            },
        ),
        root=tmp_path,
        solution_start="original",
        rounds=10,
    )
    payload = SimpleNamespace(content=b"fixture")
    with pytest.raises(ValueError, match="output is not owned"):
        MathEvolutionExecutor.continue_block(
            executor, payload, candidate_id="baseline", block=block, binding=binding, journal=None
        )
    assert list(recovery.iterdir()) == []


def test_progress_prefix_only_extends_and_never_overwrites_changed_history(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import (
        write_continuation_progress,
    )

    path = tmp_path / "rounds.json"
    first = [{"round": 6, "evidence": {"status": "complete"}}]
    second = first + [{"round": 7, "evidence": {"status": "failed"}}]
    write_continuation_progress(path, first)
    write_continuation_progress(path, second)
    saved = path.read_bytes()
    write_continuation_progress(path, first)
    assert path.read_bytes() == saved
    with pytest.raises(ValueError, match="progress changed"):
        write_continuation_progress(path, [{"round": 6, "evidence": {"status": "failed"}}])
    assert path.read_bytes() == saved


def test_progress_requires_completed_matching_journal_before_any_new_dispatch(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import (
        validate_continuation_progress,
        write_continuation_progress,
    )
    from alphahebe.runs.search_journal import SearchJournal

    path = tmp_path / "rounds.json"
    journal = SearchJournal(tmp_path / "calls.json", {})
    first = {"round": 6, "evidence": {"status": "complete"}}
    write_continuation_progress(path, [first])
    with pytest.raises(ValueError, match="lacks journal evidence"):
        validate_continuation_progress(path, journal, 5)
    journal.call({"round": 6}, lambda: {"evidence": first["evidence"]})
    validate_continuation_progress(path, journal, 5)
    write_continuation_progress(path, [first, {"round": 7, "evidence": {"status": "complete"}}])
    with pytest.raises(ValueError, match="lacks journal evidence"):
        validate_continuation_progress(path, journal, 5)


def test_first_failed_round_continues_from_original_seed_and_replays(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    artifact = "a" * 64
    failed = {
        "round": 1,
        "evidence": {
            "candidate_id": "baseline-solve-1",
            "artifact_digest": artifact,
            "status": "failed",
        },
    }
    calls = []

    def solve(index, continuation):
        calls.append((index, continuation))
        return {
            "evidence": {
                "candidate_id": f"baseline-solve-{index}",
                "artifact_digest": artifact,
                "status": "complete",
            },
            "result": {
                "records": [
                    {"task_id": "fixture", "score": index, "correct": True, "predicted": str(index)}
                ]
            },
        }

    path = tmp_path / "continuation.json"
    kwargs = dict(
        candidate_id="baseline",
        task_id="fixture",
        artifact_digest=artifact,
        total_rounds=3,
        prior_rows=[],
        prior_receipts=[failed],
        run_round=solve,
    )
    first = continue_math_rounds(SearchJournal(path, {}), **kwargs)
    assert calls == [
        (2, None),
        (3, {"task_id": "fixture", "source": "2", "score": 2.0, "correct": True}),
    ]
    assert first["receipts"][0] == failed
    assert len(first["receipts"]) == 3 and len(first["rows"]) == 2
    calls.clear()
    assert continue_math_rounds(SearchJournal(path, {}, resume=True), **kwargs) == first
    assert calls == []


def test_recovery_keeps_inherited_best_without_counting_it_as_a_new_solve(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    parent = {"task_id": "evox_fixture", "source": "best program", "score": 9.0, "correct": True}
    journal = SearchJournal(tmp_path / "calls.json", {"fixture": "inherited-best"}, resume=False)
    seen = []

    def run_round(index, continuation):
        seen.append(continuation)
        return {
            "evidence": {
                "candidate_id": f"child-solve-{index}",
                "artifact_digest": "artifact",
                "status": "complete",
            },
            "result": {
                "records": [
                    {
                        "task_id": "evox_fixture",
                        "sample_index": 0,
                        "predicted": f"program {index}",
                        "correct": True,
                        "score": float(index),
                    }
                ]
            },
        }

    kwargs = dict(
        candidate_id="child",
        task_id="evox_fixture",
        artifact_digest="artifact",
        total_rounds=3,
        prior_rows=[],
        prior_receipts=[{"round": 1, "evidence": {"status": "failed"}}],
        run_round=run_round,
        initial_continuation=parent,
    )
    result = continue_math_rounds(journal, **kwargs)
    assert seen == [parent, parent]
    assert result["best"]["score"] == 3.0
    assert len(result["receipts"]) == 3 and len(result["rows"]) == 2
    resumed = SearchJournal(tmp_path / "calls.json", {"fixture": "inherited-best"}, resume=True)
    assert continue_math_rounds(resumed, **kwargs) == result
    assert len(seen) == 2


def test_best_solution_measurements_are_serialized():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from alphahebe.integrations.diana.optimization.math_evolution import MathEvolution

    first_entered, release_first, second_started, second_entered = [
        threading.Event() for _ in range(4)
    ]

    def measure(payload, material, *, candidate_id, **kwargs):
        if candidate_id == "first":
            first_entered.set()
            assert release_first.wait(5)
        else:
            second_entered.set()
        return candidate_id

    executor = SimpleNamespace(
        solution_start="best", _solution_lock=threading.Lock(), _measure_block=measure
    )

    def second():
        second_started.set()
        return MathEvolution._execute_material(executor, None, None, candidate_id="second")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            MathEvolution._execute_material, executor, None, None, candidate_id="first"
        )
        assert first_entered.wait(5)
        next_block = pool.submit(second)
        try:
            assert second_started.wait(5)
            assert not second_entered.wait(0.1)
        finally:
            release_first.set()
        assert first.result(timeout=5) == "first"
        assert next_block.result(timeout=5) == "second"


def test_later_math_recovery_identifies_only_final_pending_search():
    from alphahebe.integrations.diana.optimization.math_continuation import pending_search_request

    baseline = {"candidate_id": "baseline", "authority": "search"}
    trial = {"candidate_id": "candidate-2", "authority": "search"}
    calls = [
        {"status": "complete", "request": baseline, "result": {}},
        {"status": "pending", "request": trial},
    ]
    assert pending_search_request(calls) == trial
    with pytest.raises(ValueError):
        pending_search_request([calls[1], calls[0]])
    with pytest.raises(ValueError):
        pending_search_request([calls[1], calls[1]])
    with pytest.raises(ValueError):
        pending_search_request([calls[0]])


def test_later_math_method_history_rejects_unknown_effects(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import (
        validate_replayable_method_history,
    )
    from alphahebe.runs.search_journal import SearchJournal

    path = tmp_path / "method.json"
    identity = {"run": "original"}
    journal = SearchJournal(path, identity)
    journal.call({"kind": "proposal"}, lambda: {"candidate": "saved"})
    validate_replayable_method_history(path, identity)
    with pytest.raises(ValueError, match="not replayable"):
        validate_replayable_method_history(path, {"run": "different"})
    with pytest.raises(RuntimeError, match="interrupted"):
        journal.call(
            {"kind": "proposal-2"}, lambda: (_ for _ in ()).throw(RuntimeError("interrupted"))
        )
    with pytest.raises(ValueError, match="not replayable"):
        validate_replayable_method_history(path, identity)
