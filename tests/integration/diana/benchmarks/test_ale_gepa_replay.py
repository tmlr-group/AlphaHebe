"""Replay uses the pinned GEPA engine, without calling the solver or model services."""

import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.benchmarks.ale_bench import public_rounds
from alphahebe.integrations.diana.runtime import native, provenance
from alphahebe.integrations.providers import openai
from alphahebe.integrations.providers.gepa_provenance import backend_identity
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from examples.text_opt_methods.harness_optimization.ale import gepa_recovery as ale_gepa_recovery
from examples.text_opt_methods.harness_optimization.ale import matched as ale_matched
from examples.text_opt_methods.harness_optimization.ale.gepa_recovery import GepaRecovery

RECIPE = (
    Path(__file__).resolve().parents[4]
    / "examples/text_opt_methods/harness_optimization/ale/ale_matched.json"
)
IDENTITY = {"task": "ahc008"}
PROMPTS = ("original", "revision-1", "revision-2")
PRIVATE_MARKER = "PRIVATE-AUDIT-MUST-NOT-REACH-GEPA"


@pytest.fixture
def gepa_settings():
    pytest.importorskip("gepa.optimize_anything")
    backend_identity()
    return ale_matched._validated_recipe(RECIPE)["gepa"]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _public_receipt(prompt, reward):
    rounds = []
    for number in range(1, ale_matched.SOLVER_ROUNDS + 1):
        row = {"round": number, "finish_reason": "stop"}
        if reward is None:
            rounds.append(row | {"outcome": "no_submission"})
            continue
        source = hashlib.sha256(f"{prompt}:{number}".encode()).hexdigest()
        rounds.append(
            row
            | {
                "source_sha256": source,
                "public": {
                    "source_sha256": source,
                    "evaluation_mode": "public",
                    "public_seed_count": 50,
                    "case_results": [{"verdict": "ACCEPTED"}] * 50,
                    "judge_result": "ACCEPTED",
                    "score_type": "maximize",
                    "allow_score_non_ac": False,
                    "absolute_score": reward - (number - 1) / 100,
                },
            }
        )
    record = {
        "task_metadata": {"score_type": "maximize"},
        "metadata": {
            "ale_feedback": {
                "rounds": rounds,
                "selected_round": 1 if reward is not None else None,
                "outcome": "selected" if reward is not None else "no_submission",
            }
        },
    }
    return public_rounds(record, rounds=ale_matched.SOLVER_ROUNDS)


def _private_audit(public):
    selected = public["selected_round"]
    if selected is None:
        return {
            "task_id": "ale_bench_ahc008",
            "selected_round": None,
            "source_sha256": None,
            "status": "not_applicable",
        }
    return {
        "task_id": "ale_bench_ahc008",
        "selected_round": selected,
        "source_sha256": public["rounds"][selected - 1]["source_sha256"],
        "status": "completed",
        "aggregate": {"verdict": "ACCEPTED", "reported_cases": 50, "absolute_score": 99.0},
        "evidence": PRIVATE_MARKER,
    }


def _recovery(baseline):
    version = {"system_prompt": PROMPTS[0], "extension": None}
    return GepaRecovery(
        public=baseline,
        private_audit=_private_audit(baseline),
        proposal=PROMPTS[1],
        origin={
            "run_id": "synthetic-interrupted",
            "measurement_id": digest({"measurement": IDENTITY, "version": version}),
        },
    )


class _Reflection:
    def __init__(self, proposals):
        self._proposals = iter(proposals)
        self.requests = []

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        request = json.dumps(messages)
        assert PRIVATE_MARKER not in request
        assert "search_reward" in request
        assert timeout_s is None
        # Linked runs get new storage identities; every public observation and
        # bit of proposal context must still match the uninterrupted arm.
        self.requests.append(
            [
                (
                    message["role"],
                    re.sub(r'"measurement_id": "[0-9a-f]{64}"', "", message["content"]),
                )
                for message in messages
            ]
        )
        proposal = next(self._proposals)
        return MessageLLMResult(
            json.dumps({"prompt": proposal}), f"reflection-{proposal}", {"physical_attempts": 1}
        )


class _Measurements:
    def __init__(self, evidence, *, failing_prompt=None):
        self.evidence = evidence
        self.failing_prompt = failing_prompt
        self.requests = []

    def __call__(self, prompt, extension, root):
        assert extension is None
        self.requests.append(prompt)
        if prompt == self.failing_prompt:
            raise ConnectionError("offline solver transport disconnected")
        receipt = self.evidence[prompt]
        audit = json.dumps(_private_audit(receipt))
        (root / "private-audit.json").write_text(audit, encoding="utf-8")
        return receipt


def _run(output, settings, reflection, measurements, *, recovery=None):
    return ale_matched.run_search(
        output=output,
        identity=IDENTITY,
        method="gepa",
        prompt=PROMPTS[0],
        settings=settings,
        model=reflection,
        measure=measurements,
        recovery=recovery,
    )


@pytest.mark.parametrize(
    ("scores", "winner"),
    [
        ((0.25, 0.55, 0.45), 1),  # Recorded proposal wins and becomes the next parent.
        ((0.25, 0.15, 0.20), 0),  # Losing recorded proposal does not become the parent.
        ((0.25, None, 0.75), 2),  # Genuine no-submission remains unscored.
    ],
)
def test_resumed_and_uninterrupted_gepa_make_same_public_decisions(
    tmp_path, gepa_settings, scores, winner
):
    evidence = {
        prompt: _public_receipt(prompt, score)
        for prompt, score in zip(PROMPTS, scores, strict=True)
    }
    fresh_model, replay_model = _Reflection(PROMPTS[1:]), _Reflection(PROMPTS[2:])
    fresh_measure, replay_measure = _Measurements(evidence), _Measurements(evidence)
    fresh_root, replay_root = tmp_path / "fresh", tmp_path / "replay"

    fresh = _run(fresh_root, gepa_settings, fresh_model, fresh_measure)
    recovery = _recovery(evidence[PROMPTS[0]])
    replay = _run(replay_root, gepa_settings, replay_model, replay_measure, recovery=recovery)

    assert fresh_measure.requests == list(PROMPTS)
    assert replay_measure.requests == list(PROMPTS[1:])
    assert len(fresh_model.requests) == 2
    assert len(replay_model.requests) == 1
    assert replay_model.requests[0] == fresh_model.requests[1]
    for output, result in ((fresh_root, fresh), (replay_root, replay)):
        rows = result["measurements"]
        assert [row["search_reward"] for row in rows] == list(scores)
        assert result["public_selected"] == rows[winner]["measurement_id"]
        assert result["solver_rounds_completed"] == 15
        assert [
            _read(output / row["path"] / "harness.json")["system_prompt"] for row in rows
        ] == list(PROMPTS)
        public_paths = [
            output / "method.json",
            output / "summary.json",
            *output.glob("*/public.json"),
        ]
        for path in public_paths:
            assert PRIVATE_MARKER not in path.read_text(encoding="utf-8")
    assert _read(replay_root / "measurement-00" / "private-audit.json") == _private_audit(
        evidence[PROMPTS[0]]
    )
    assert replay["measurement_requests"] == fresh["measurement_requests"]
    assert replay["reused_proposals"] == 1
    assert (fresh["reused_solver_rounds"], fresh["new_solver_rounds"]) == (0, 15)
    assert (replay["reused_solver_rounds"], replay["new_solver_rounds"]) == (5, 10)
    fresh_method = _read(fresh_root / "method.json")
    replay_method = _read(replay_root / "method.json")
    for field in ("calls", "candidate_count", "val_history", "best_val", "stop_reason"):
        assert replay_method[field] == fresh_method[field]
    assert replay_method["calls"]["reflection"] == 2
    for method, attempts in ((fresh_method, 2), (replay_method, 1)):
        reflection = method["call_accounting"]["outcomes"]["reflection"]
        assert (reflection["completed"], reflection["known_physical_attempts"]) == (2, attempts)


def test_replayed_proposal_transport_failure_does_not_publish_public_score(tmp_path, gepa_settings):
    baseline = _public_receipt(PROMPTS[0], 0.25)
    measurements = _Measurements({PROMPTS[0]: baseline}, failing_prompt=PROMPTS[1])
    reflection = _Reflection(())
    output = tmp_path / "interrupted"

    with pytest.raises(ConnectionError, match="offline solver transport disconnected"):
        _run(output, gepa_settings, reflection, measurements, recovery=_recovery(baseline))

    assert measurements.requests == [PROMPTS[1]]
    assert not reflection.requests
    assert _read(output / "measurement-00" / "public.json")["search_reward"] == 0.25
    assert not (output / "measurement-01" / "public.json").exists()
    assert not (output / "summary.json").exists()


def test_cli_restores_only_first_candidates_solver_rounds(tmp_path, monkeypatch, gepa_settings):
    pytest.importorskip("alphadiana")
    from alphadiana.benchmarks.ale_bench import ALEBenchBenchmark

    recipe = _read(RECIPE)
    baseline = recipe["solver"]["system_prompt"]
    prior_candidate = PROMPTS[1]
    later_candidate = PROMPTS[2]
    prefix = {"task_id": "ale_bench_ahc008", "rounds": [{"round": n} for n in range(1, 5)]}
    old = tmp_path / "old"
    checkpoint = tmp_path / "checkpoint"
    output = tmp_path / "fresh"
    pub = _public_receipt(baseline, 0.25)
    recovery = GepaRecovery(pub, _private_audit(pub), prior_candidate, {}, candidate_prefix=prefix)
    effects = []
    model = _Reflection((later_candidate,))
    model.run_identity = {}
    checkpoint_task = object()

    def load_recovery(path, **kwargs):
        assert path == old
        assert kwargs["candidate_checkpoint"] == checkpoint
        assert kwargs["candidate_receipt_sha256"] == "f" * 64
        assert kwargs["task"] is checkpoint_task
        return recovery

    def live_measure(_recipe, task, _solver, prompt, extension, root, *, resume_prefix):
        assert task == "ahc008" and extension is None
        effects.append((root.name, prompt, resume_prefix))
        if prompt == prior_candidate:
            return _public_receipt(prompt, 0.55)
        return _public_receipt(prompt, 0.75)

    monkeypatch.setenv("ALE_SOLVER_API_KEY", "solver-fixture-token")
    monkeypatch.setenv("OPENAI_API_KEY", "reflection-fixture-token")
    monkeypatch.setattr(provenance, "verify_runtime", lambda: {})
    monkeypatch.setattr(
        native, "native_harness", lambda: SimpleNamespace(validate_config=lambda *_a, **_k: None)
    )
    monkeypatch.setattr(openai, "OpenAIMessageLLM", lambda **_kw: model)
    monkeypatch.setattr(ALEBenchBenchmark, "load_tasks", lambda *_a, **_kw: (checkpoint_task,))
    monkeypatch.setattr(ale_gepa_recovery, "load_gepa_recovery", load_recovery)
    monkeypatch.setattr(ale_matched, "_measure", live_measure)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ale_matched",
            str(RECIPE),
            "--task",
            "ahc008",
            "--method",
            "gepa",
            "--output",
            str(output),
            "--solver-image",
            "mock",
            "--solver-api-base",
            "http://10.0.2.2:8000/v1",
            "--reflection-base-url",
            "http://127.0.0.1:8000/v1",
            "--resume-gepa-from",
            str(old),
            "--resume-gepa-baseline-sha256",
            "a" * 64,
            "--resume-gepa-proposal-sha256",
            "b" * 64,
            "--resume-gepa-candidate-from",
            str(checkpoint),
            "--resume-gepa-candidate-receipt-sha256",
            "f" * 64,
        ],
    )

    ale_matched.main()

    assert effects == [
        ("measurement-01", prior_candidate, prefix),
        ("measurement-02", later_candidate, None),
    ]
    assert len(model.requests) == 1
    report = _read(output / "summary.json")
    assert (report["reused_solver_rounds"], report["new_solver_rounds"]) == (9, 6)


@pytest.mark.parametrize("via_symlink", [False, True])
def test_cli_rejects_output_inside_archive(tmp_path, monkeypatch, capsys, via_symlink):
    archive = tmp_path / "old"
    archive.mkdir()
    parent = archive
    if via_symlink:
        parent = tmp_path / "alias"
        parent.symlink_to(archive, target_is_directory=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ale_matched",
            str(RECIPE),
            "--task",
            "ahc008",
            "--method",
            "gepa",
            "--output",
            str(parent / "measurement-02"),
            "--solver-image",
            "unused",
            "--solver-api-base",
            "unused",
            "--resume-gepa-from",
            str(archive),
            "--resume-gepa-baseline-sha256",
            "unused",
            "--resume-gepa-proposal-sha256",
            "unused",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        ale_matched.main()

    assert exc.value.code == 2
    assert "Recovery output must be outside the original archive" in capsys.readouterr().err
    assert not list(archive.iterdir())
