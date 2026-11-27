"""Real train, durable versioning, independent Diana promotion, export and replay.

Select one idle GPU and the matching isolated SFT or GRPO environment:
    CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_lifecycle.py sft /new/output
    CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_lifecycle.py grpo /new/output
"""

import json
import math
import os
import signal
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from verify_sampling import create_tiny_checkpoint

from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.models.evaluation import DianaModelEvaluator
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from alphahebe.optimization.lifecycle.model import ModelOptimizationController
from alphahebe.optimization.methods.model.sft.selection import SFTSelection
from alphahebe.runs import RunRepository
from alphahebe.runs.models import export_model, resolve_exported_model
from alphahebe.runs.operations import inspect_run


def parameter_layout(model):
    """Record the consumer's exact tensor names, shapes and dtypes."""
    return {
        name: {"dtype": str(value.dtype), "shape": list(value.shape)}
        for name, value in sorted(model.state_dict().items())
    }


def verify_loaded_parameters(model, checkpoint, expected_layout):
    """Compare the actual loaded tensors with their published saved values."""
    import torch
    from safetensors import safe_open

    if parameter_layout(model) != expected_layout:
        raise AssertionError("loaded parameter layout differs from the expected consumer")
    state = model.state_dict()
    observed = set()
    for entry in checkpoint.files:
        if not entry.path.endswith(".safetensors"):
            continue
        with safe_open(
            Path(checkpoint.directory) / entry.path, framework="pt", device="cpu"
        ) as saved:
            for name in saved.keys():
                if name not in state or name in observed:
                    raise AssertionError("saved parameter names differ from the loaded model")
                actual = state[name].detach().cpu()
                if not torch.equal(actual, saved.get_tensor(name).to(actual.dtype)):
                    raise AssertionError("loaded parameter values differ from the saved checkpoint")
                observed.add(name)
    if observed != set(state):
        raise AssertionError("saved checkpoint does not contain every loaded parameter")
    return len(observed)


def reload_exports(specification):
    """Load candidate, selected model, then the preserved baseline in a fresh consumer.

    This is checkpoint reload/rollback, not a hot deployment switch or a new
    promotion decision. The selected model can legitimately be the baseline.
    """
    reports = []
    for label in ("candidate", "selected", "baseline"):
        expected = specification[label]
        directory = Path(expected["directory"])
        location = json.loads((directory / "model-location.json").read_text())
        assert location["version_id"] == expected["version_id"]
        checkpoint = resolve_exported_model(directory)
        assert asdict(checkpoint.policy) == expected["policy"]
        model, tokenizer = load_checkpoint(checkpoint, device="cpu")
        try:
            checked = verify_loaded_parameters(model, checkpoint, expected["parameter_layout"])
        except AssertionError as error:
            raise AssertionError(f"{label} loaded different model tensors") from error
        reports.append({"role": label, **expected, "checked_parameters": checked})
        del model, tokenizer
    return {"mode": "fresh_consumer_checkpoint_reload", "loads": reports}


@contextmanager
def replay_deadline(seconds):
    """Interrupt this owner so the actual worker's cleanup can finish in its finally."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Replay deadline requires the main thread")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Replay deadline must be positive and finite")
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer != (0.0, 0.0):
        raise RuntimeError("Replay deadline refuses an active or periodic real-time timer")
    previous_handler = signal.getsignal(signal.SIGALRM)

    def expire(signum, frame):
        raise TimeoutError("Model evaluation replay exceeded its deadline")

    signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def replay_evaluation(repository_path, spec_path, output, execution_id, idempotency_key):
    """Reopen history here; the actual Diana model worker is a fresh owned process."""
    with replay_deadline(240):
        spec = json.loads(Path(spec_path).read_text())
        envelope = EvaluationEnvelope(**spec.pop("envelope"))
        evaluator = DianaModelEvaluator(RunRepository(repository_path), output, envelope, **spec)
        return asdict(evaluator.replay(execution_id, idempotency_key=idempotency_key))


def load_in_fresh_consumer(spec_path, output):
    from alphacore.execution.owned_process import run_process_group

    stdout = output / "reload-result.json"
    with stdout.open("xb") as result, (output / "reload.log").open("xb") as log:
        completed = run_process_group(
            [sys.executable, str(Path(__file__).resolve()), "--reload", str(spec_path)],
            timeout=180,
            terminate_grace=0,
            stdout=result,
            stderr=log,
        )
    completed.check_returncode()
    return json.loads(stdout.read_text())


def main():
    algorithm = sys.argv[1]
    if algorithm not in {"sft", "grpo"}:
        raise ValueError("select sft or grpo")
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    output = Path(sys.argv[2]).absolute()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    baseline = create_tiny_checkpoint(
        output / "baseline",
        hidden_size=128 if algorithm == "grpo" else 32,
        num_attention_heads=2 if algorithm == "grpo" else 4,
    )
    training = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "task_retries": 0,
            "benchmark_config": {
                "problems": [
                    {"id": "train-red", "problem": "choose red", "answer": "red"},
                    {"id": "train-blue", "problem": "choose blue", "answer": "blue"},
                ]
            },
        },
        timeout_seconds=180,
    )
    heldout = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "task_retries": 0,
            "benchmark_config": {
                "problems": [
                    {"id": "heldout-color", "problem": "choose color", "answer": "blue"},
                    {"id": "heldout-answer", "problem": "red or blue", "answer": "red"},
                ]
            },
        },
        timeout_seconds=180,
    )
    repository = RunRepository(output / "history", protected_access_token="offline-smoke-authority")
    settings = {
        "task_ids": ("heldout-color", "heldout-answer"),
        "max_new_tokens": 4,
        "temperature": 1.0,
        "seed": 41,
        "device": "cpu",
    }
    evaluator = DianaModelEvaluator(repository, output / "private-evaluation", heldout, **settings)
    trainer = VerlTrainingBackend(
        sys.executable,
        output / "jobs",
        training,
        gpu=gpu,
        harness=ModelHarnessConfig("hebe_local_model") if algorithm == "sft" else None,
        timeout_seconds=900,
        library_path=os.environ.get("LD_LIBRARY_PATH"),
    )
    plan = SamplingPlan(
        "grpo-round" if algorithm == "grpo" else "sft-data",
        baseline.policy,
        ("train-red", "train-blue"),
        16 if algorithm == "grpo" else 2,
        1 if algorithm == "grpo" else 4,
        1.0,
        23,
    )
    request = ModelTrainingRequest(
        algorithm,
        baseline,
        plan,
        2,
        0.001,
        8 if algorithm == "grpo" else 2,
        64,
        data_selection=SFTSelection("all_valid", top_k_per_task=1) if algorithm == "sft" else None,
    )
    result = ModelOptimizationController(repository, trainer, evaluator).run("model-smoke", request)
    from alphahebe.artifacts.model import ModelCheckpoint

    candidate = ModelCheckpoint.from_payload(
        repository.load_payload(result.candidate_versions[-1].version_id)
    )
    before, _ = load_checkpoint(baseline)
    after, _ = load_checkpoint(candidate)
    delta = max(
        (after.state_dict()[key].float() - value.float()).abs().max().item()
        for key, value in before.state_dict().items()
    )
    assert delta > 0
    parameter_layouts = {
        result.baseline_version.version_id: parameter_layout(before),
        result.candidate_versions[-1].version_id: parameter_layout(after),
    }
    del before, after
    native_output = output / "jobs" / result.training_execution_id / "native"
    native = json.loads((native_output / "result.json").read_text())
    if algorithm == "grpo":
        from verify_grpo import verify_numeric_boundary, verify_policy_rounds

        verify_policy_rounds(native["rounds"], baseline, candidate)
        numeric = verify_numeric_boundary(native_output, native["rounds"], baseline)
    else:
        numeric = native["metrics"]
    assert result.decision.outcome in {"promoted", "retained"}
    assert len(repository.list_versions("model-smoke")) == (3 if algorithm == "grpo" else 2)
    assert result.selected_version.version_id == result.decision.selected_version_id
    assert repository.current_version("model-smoke") == result.selected_version.version_id
    reload_specification = {}
    for label, version in (
        ("candidate", result.candidate_versions[-1]),
        ("selected", result.selected_version),
        ("baseline", result.baseline_version),
    ):
        checkpoint = ModelCheckpoint.from_payload(repository.load_payload(version.version_id))
        export_name = "exported-model" if label == "candidate" else "exported-" + label
        exported = export_model(repository, version.version_id, output / export_name)
        reload_specification[label] = {
            "directory": str(exported),
            "version_id": version.version_id,
            "policy": asdict(checkpoint.policy),
            "parameter_layout": parameter_layouts[version.version_id],
        }
    reload_spec = output / "reload-spec.json"
    reload_spec.write_text(json.dumps(reload_specification))
    reload_evidence = load_in_fresh_consumer(reload_spec, output)
    assert [item["role"] for item in reload_evidence["loads"]] == [
        "candidate",
        "selected",
        "baseline",
    ]
    spec = output / "private-evaluation-spec.json"
    spec.write_text(json.dumps({"envelope": asdict(heldout), **settings}))
    execution_id = result.decision.candidate_execution_id
    replay_evidence = replay_evaluation(
        repository.root,
        spec,
        output / "private-replay",
        execution_id,
        "owner-local-replay",
    )
    assert replay_evidence["status"] == "complete"
    reopened = RunRepository(repository.root)
    replays = [
        item
        for item in reopened.list_executions("model-smoke")
        if item.replay_of_execution_id == execution_id
    ]
    assert len(replays) == 1 and replays[0].status == "complete"
    assert reopened.get_promotion(result.decision.decision_id) == result.decision
    assert reopened.current_version("model-smoke") == result.selected_version.version_id
    report = {
        "status": "passed",
        "algorithm": algorithm,
        "maximum_parameter_change": delta,
        "decision": asdict(result.decision),
        "selected_version_id": result.selected_version.version_id,
        "exported_model_reload_in_new_process": True,
        "exported_version_id": result.candidate_versions[-1].version_id,
        "selected_consumer_and_baseline_rollback": reload_evidence,
        "linked_diana_replay": True,
        "replay_driver": "same_process_reopened_repository",
        "replay_model_worker": "fresh_process",
        "replay_score": replay_evidence["score"],
        "numeric": numeric,
        "history": inspect_run(reopened, "model-smoke"),
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--reload":

        def cancel(signum, frame):
            raise KeyboardInterrupt("lifecycle verification cancellation requested")

        signal.signal(signal.SIGTERM, cancel)
        evidence = reload_exports(json.loads(Path(sys.argv[2]).read_text()))
        print(json.dumps(evidence, allow_nan=False))
    else:
        main()
