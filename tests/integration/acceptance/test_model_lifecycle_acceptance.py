"""Recipe oracles use constructed CPU tensors; these tests do not qualify GPU training."""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def recipes(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    directory = Path(__file__).resolve().parents[3] / "examples/model_opt_methods"
    # Only the archived examples directory, never a first-party source package.
    monkeypatch.syspath_prepend(str(directory))
    result = []
    for name in ("verify_lifecycle", "verify_grpo"):
        spec = importlib.util.spec_from_file_location(name, directory / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result.append(module)
    return result


@dataclass(frozen=True)
class Policy:
    weights_digest: str
    tokenizer_digest: str = "tokenizer"
    chat_template_digest: str = "template"


def test_grpo_requires_both_policy_transitions(recipes):
    _, grpo = recipes
    baseline = SimpleNamespace(policy=Policy("baseline"))
    candidate = SimpleNamespace(policy=Policy("step2"))
    rounds = [
        {"step": 1, "policy": asdict(baseline.policy)},
        {"step": 2, "policy": asdict(Policy("step1"))},
    ]
    grpo.verify_policy_rounds(rounds, baseline, candidate)
    for invalid in (
        rounds[:1],
        [rounds[0], {"step": 2, "policy": rounds[0]["policy"]}],
        [rounds[0], {"step": 2, "policy": asdict(candidate.policy)}],
        [{"step": 1, "policy": asdict(Policy("foreign"))}, rounds[1]],
    ):
        with pytest.raises(AssertionError):
            grpo.verify_policy_rounds(invalid, baseline, candidate)


def test_parameter_layout_binds_actual_names_dtype_and_shape(recipes):
    import torch

    lifecycle, _ = recipes
    tensor = torch.tensor([1.0, 2.0])

    def layout(value):
        return lifecycle.parameter_layout(SimpleNamespace(state_dict=lambda: {"weight": value}))

    original = layout(tensor)
    assert layout(tensor.clone()) == original
    assert layout(tensor + 0.01) == original
    assert layout(tensor.reshape(1, 2)) != original
    assert layout(tensor.to(torch.bfloat16)) != original
    assert layout(torch.tensor(1.0))


@pytest.mark.parametrize("selected", ["candidate", "baseline"])
def test_reload_loads_actual_selected_then_preserved_baseline(
    recipes, tmp_path, monkeypatch, selected
):
    import torch
    from safetensors.torch import save_file

    lifecycle, _ = recipes
    specification = {}
    loaded = []
    checkpoints = {}
    for role, identity in (
        ("candidate", "candidate"),
        ("selected", selected),
        ("baseline", "baseline"),
    ):
        directory = tmp_path / role
        directory.mkdir()
        (directory / "model-location.json").write_text(json.dumps({"version_id": identity}))
        checkpoint = SimpleNamespace(
            directory=directory,
            policy=Policy(identity),
            files=[SimpleNamespace(path="model.safetensors")],
        )
        checkpoints[directory] = checkpoint
        tensor = torch.tensor([2.0 if identity == "candidate" else 1.0])
        save_file({"weight": tensor}, directory / "model.safetensors")
        model = SimpleNamespace(state_dict=lambda tensor=tensor: {"weight": tensor})
        checkpoint.model = model
        specification[role] = {
            "directory": str(directory),
            "version_id": identity,
            "policy": asdict(checkpoint.policy),
            "parameter_layout": lifecycle.parameter_layout(model),
        }

    def load(checkpoint, *, device):
        assert device == "cpu"
        loaded.append(checkpoint.policy.weights_digest)
        return checkpoint.model, object()

    monkeypatch.setattr(
        lifecycle, "resolve_exported_model", lambda directory: checkpoints[directory]
    )
    monkeypatch.setattr(lifecycle, "load_checkpoint", load)
    report = lifecycle.reload_exports(specification)
    assert loaded == ["candidate", selected, "baseline"]
    assert report["mode"] == "fresh_consumer_checkpoint_reload"
    assert [item["version_id"] for item in report["loads"]] == loaded

    # A valid manifest is insufficient when the actual loader returns stale tensors.
    checkpoints[tmp_path / "selected"].model = checkpoints[
        tmp_path / ("baseline" if selected == "candidate" else "candidate")
    ].model
    with pytest.raises(AssertionError, match="selected loaded different"):
        lifecycle.reload_exports(specification)


def test_replay_uses_public_api_with_exact_spec_and_execution(recipes, tmp_path, monkeypatch):
    lifecycle, _ = recipes
    source = {"envelope": {"configuration": {"benchmark_name": "custom"}}, "seed": 41}
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(source))
    calls = []
    envelope = object()
    repository = object()

    @dataclass
    class Evidence:
        status: str = "complete"

    class Evaluator:
        def __init__(self, actual_repository, output, actual_envelope, **settings):
            assert actual_repository is repository and actual_envelope is envelope
            assert output == tmp_path / "replay" and settings == {"seed": 41}

        def replay(self, execution_id, *, idempotency_key):
            calls.append((execution_id, idempotency_key))
            return Evidence()

    def make_envelope(**kwargs):
        assert kwargs == source["envelope"]
        return envelope

    monkeypatch.setattr(lifecycle, "EvaluationEnvelope", make_envelope)
    monkeypatch.setattr(lifecycle, "RunRepository", lambda path: repository)
    monkeypatch.setattr(lifecycle, "DianaModelEvaluator", Evaluator)
    assert lifecycle.replay_evaluation(
        tmp_path, spec, tmp_path / "replay", "original", "replay"
    ) == {"status": "complete"}
    assert calls == [("original", "replay")]
    assert json.loads(spec.read_text()) == source


@pytest.mark.parametrize("failure", [None, ValueError("replay failed")])
def test_replay_deadline_restores_prior_handler_on_normal_and_error(recipes, failure):
    lifecycle, _ = recipes
    prior_handler = signal.getsignal(signal.SIGALRM)
    prior_timer = signal.getitimer(signal.ITIMER_REAL)
    assert prior_timer == (0.0, 0.0)
    try:
        with lifecycle.replay_deadline(2):
            assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
            if failure is not None:
                raise failure
    except ValueError as error:
        assert error is failure
    assert signal.getsignal(signal.SIGALRM) == prior_handler
    assert signal.getitimer(signal.ITIMER_REAL) == prior_timer


def test_replay_refuses_to_replace_an_existing_alarm(recipes):
    lifecycle, _ = recipes
    previous = signal.getitimer(signal.ITIMER_REAL)
    handler = signal.getsignal(signal.SIGALRM)
    assert previous == (0.0, 0.0)
    signal.setitimer(signal.ITIMER_REAL, 60)
    try:
        with pytest.raises(RuntimeError, match="active"):
            with lifecycle.replay_deadline(240):
                pytest.fail("Replay must not begin under another alarm")
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 60
        assert signal.getsignal(signal.SIGALRM) == handler
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous)


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan"), True])
def test_replay_deadline_refuses_invalid_bound_before_dispatch(recipes, seconds):
    lifecycle, _ = recipes
    with pytest.raises(ValueError, match="positive and finite"):
        with lifecycle.replay_deadline(seconds):
            pytest.fail("Invalid deadline dispatched")


def test_replay_deadline_reclaims_real_owned_worker(recipes):
    from alphacore.execution.owned_process import run_process_group

    lifecycle, _ = recipes
    processes = []
    prior_handler = signal.getsignal(signal.SIGALRM)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="replay exceeded"):
        with lifecycle.replay_deadline(0.2):
            run_process_group(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                timeout=30,
                terminate_grace=0,
                on_spawn=processes.append,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    assert len(processes) == 1 and time.monotonic() - started < 5
    with pytest.raises(ProcessLookupError):
        os.kill(processes[0], 0)
    assert signal.getsignal(signal.SIGALRM) == prior_handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
