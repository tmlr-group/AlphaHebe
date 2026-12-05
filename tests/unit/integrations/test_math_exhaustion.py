"""Exhausted blocks keep failed solve costs without refilling scientific slots."""

import json
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from alphahebe import ExecutionEvidence
from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.optimization import math_evolution
from alphahebe.integrations.diana.optimization.automatic_recovery import _exhausted_math_block
from alphahebe.integrations.diana.optimization.math_continuation import read_partial_block
from alphahebe.optimization.evidence import ExecutionCost
from alphahebe.runs.search_journal import SearchJournal


def fixture_block(root, *, rounds=3):
    block = root / ("a" * 32)
    block.mkdir()
    receipts = [
        {
            "round": index,
            "evidence": asdict(
                ExecutionEvidence(
                    f"candidate-solve-{index}",
                    "failed",
                    artifact_digest="artifact",
                    error="provider unavailable",
                    cost=ExecutionCost(model_calls=1, tool_calls=2),
                )
            ),
        }
        for index in range(1, rounds + 1)
    ]
    (block / "rounds.json").write_text(json.dumps(receipts))
    binding = {
        "schema": "alphahebe.math-block-continuation.v1",
        "rounds_digest": digest(receipts),
        "consumed": rounds,
        "result_digests": {},
    }
    return block, binding


def test_exhausted_block_requires_exact_candidate_artifact_count_and_unique_owner(tmp_path):
    block, binding = fixture_block(tmp_path)
    executor = SimpleNamespace(root=tmp_path, rounds=3)
    request = {"candidate_id": "candidate", "digest": "artifact"}
    assert _exhausted_math_block(executor, request) == block
    rows, receipts = read_partial_block(
        block, binding, candidate_id="candidate", artifact_digest="artifact", total_rounds=3
    )
    assert rows == [] and len(receipts) == 3
    with pytest.raises(ValueError, match="terminal failed"):
        read_partial_block(
            block, binding, candidate_id="candidate", artifact_digest="artifact", total_rounds=4
        )
    for wrong in [{**request, "candidate_id": "other"}, {**request, "digest": "other"}]:
        with pytest.raises(ValueError, match="unique bound"):
            _exhausted_math_block(executor, wrong)
    other = tmp_path / ("b" * 32)
    other.mkdir()
    (other / "rounds.json").write_bytes((block / "rounds.json").read_bytes())
    with pytest.raises(ValueError, match="unique bound"):
        _exhausted_math_block(executor, request)


def test_exhausted_continuation_runs_no_solver_and_retains_all_failed_costs(tmp_path):
    import hashlib

    payload = SimpleNamespace(content=b"fixture")
    artifact = hashlib.sha256(payload.content).hexdigest()
    block, binding = fixture_block(tmp_path)
    receipts = json.loads((block / "rounds.json").read_text())
    for receipt in receipts:
        receipt["evidence"]["artifact_digest"] = artifact
    (block / "rounds.json").write_text(json.dumps(receipts))
    binding["rounds_digest"] = digest(receipts)
    executor = SimpleNamespace(
        root=tmp_path,
        rounds=3,
        solution_start="original",
        recover_failures=True,
        envelope=SimpleNamespace(
            timeout_seconds=None,
            configuration={
                "benchmark_config": {"problems": [{"id": "fixture", "path": "fixture"}]}
            },
        ),
        materializer=SimpleNamespace(load=lambda _: "fixture"),
        _staged_candidate=lambda _: nullcontext("fixture"),
        _save_best=lambda *args: None,
        runtime="podman",
        evaluator_digest="evaluator",
    )
    journal = SearchJournal(tmp_path / "continuation.json", binding)
    evidence = math_evolution.MathEvolution.continue_block(
        executor, payload, candidate_id="candidate", block=block, binding=binding, journal=journal
    )
    assert evidence.status == "failed" and evidence.score is None
    assert evidence.cost.model_calls == 3 and evidence.cost.tool_calls == 6
    assert journal.state["calls"] == []
    result_path = tmp_path / evidence.trajectory_refs[0][8:] / "result.json"
    result = json.loads(result_path.read_text())
    assert result["records"] == result["math_rounds"] == []
    assert result["round_receipts"] == receipts
    report = math_evolution.math_report(executor, {"candidate": evidence}, tmp_path)
    assert report["solves"] == 3
    assert all(row["status"] == "failed" and row["score"] is None for row in report["curve"])


def test_new_exhausted_block_returns_terminal_receipt_instead_of_raising(tmp_path, monkeypatch):

    calls = []

    class FailedRound:
        def __init__(self, *args):
            pass

        def _run_material(self, payload, material, *, candidate_id, **kwargs):
            calls.append(candidate_id)
            return ExecutionEvidence(
                candidate_id,
                "failed",
                artifact_digest="artifact",
                error="provider unavailable",
                cost=ExecutionCost(model_calls=1),
            ), None

    monkeypatch.setattr(math_evolution, "DianaExecutor", FailedRound)
    # _measure_block only requires dataclass replacement of the envelope.
    from dataclasses import dataclass

    @dataclass
    class Envelope:
        configuration: dict
        timeout_seconds: float | None = None
        imports: tuple = ()

    executor = SimpleNamespace(
        root=tmp_path,
        rounds=3,
        solution_start="original",
        recover_failures=True,
        envelope=Envelope(
            {"benchmark_config": {"problems": [{"id": "fixture", "path": "fixture"}]}}
        ),
        _prior_solution=lambda: None,
        _save_best=lambda *args: None,
        runtime="podman",
        evaluator_digest="evaluator",
    )
    evidence = math_evolution.MathEvolution._measure_block(
        executor, SimpleNamespace(content=b"fixture"), "material", candidate_id="candidate"
    )
    assert evidence.status == "failed" and evidence.score is None
    assert evidence.error == "SearchNoSubmission: All math solve slots failed; no official score"
    assert evidence.cost.model_calls == 3
    assert calls == [f"candidate-solve-{index}" for index in range(1, 4)]
    result = json.loads((tmp_path / evidence.trajectory_refs[0][8:] / "result.json").read_text())
    assert result["records"] == [] and len(result["round_receipts"]) == 3
