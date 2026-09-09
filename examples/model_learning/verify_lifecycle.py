"""Real train, durable versioning, independent Diana promotion, export and replay.

Select one idle GPU and the matching isolated SFT or GRPO environment:
    CUDA_VISIBLE_DEVICES=0 python examples/model_learning/verify_lifecycle.py sft /new/output
    CUDA_VISIBLE_DEVICES=0 python examples/model_learning/verify_lifecycle.py grpo /new/output
"""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from verify_sampling import create_tiny_checkpoint

from alphahebe.control.model import ModelOptimizationController
from alphahebe.integrations.apollo.jobs import ApolloTrainingBackend
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.integrations.diana.model_evaluation import DianaModelEvaluator
from alphahebe.integrations.huggingface import load_checkpoint
from alphahebe.runs import RunRepository
from alphahebe.runs.models import export_model
from alphahebe.runs.operations import inspect_run
from alphahebe.search.model.sampling import SamplingPlan
from alphahebe.search.model.selection import SFTSelection
from alphahebe.search.model.training import ModelTrainingRequest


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
    trainer = ApolloTrainingBackend(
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
    del before, after
    native_output = output / "jobs" / result.training_execution_id / "native"
    native = json.loads((native_output / "result.json").read_text())
    if algorithm == "grpo":
        from verify_grpo import verify_numeric_boundary

        numeric = verify_numeric_boundary(native_output, native["rounds"], baseline)
    else:
        numeric = native["metrics"]
    assert result.decision.outcome in {"promoted", "retained"}
    assert len(repository.list_versions("model-smoke")) == (3 if algorithm == "grpo" else 2)
    exported = export_model(
        repository, result.candidate_versions[-1].version_id, output / "exported-model"
    )
    load_code = (
        "import json,sys; from dataclasses import asdict; "
        "from alphahebe.runs.models import load_exported_model; "
        "from alphahebe.integrations.huggingface import load_checkpoint; "
        "c=load_exported_model(sys.argv[1]); m,t=load_checkpoint(c); "
        "print(json.dumps(asdict(c.policy)))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", load_code, str(exported)],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    assert json.loads(loaded.stdout) == asdict(candidate.policy)
    spec = output / "private-evaluation-spec.json"
    spec.write_text(json.dumps({"envelope": asdict(heldout), **settings}))
    execution_id = result.decision.candidate_execution_id
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphahebe.integrations.diana.model_evaluation",
            str(repository.root),
            str(spec),
            str(output / "private-replay"),
            execution_id,
            "fresh-process-replay",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=240,
    )
    replay_evidence = json.loads(replay.stdout)
    assert replay_evidence["status"] == "complete"
    reopened = RunRepository(repository.root)
    replays = [
        item
        for item in reopened.list_executions("model-smoke")
        if item.replay_of_execution_id == execution_id
    ]
    assert len(replays) == 1 and replays[0].status == "complete"
    assert reopened.get_promotion(result.decision.decision_id) == result.decision
    report = {
        "status": "passed",
        "algorithm": algorithm,
        "maximum_parameter_change": delta,
        "decision": asdict(result.decision),
        "selected_version_id": result.selected_version.version_id,
        "exported_model_reload_in_new_process": True,
        "exported_version_id": result.candidate_versions[-1].version_id,
        "linked_diana_replay_in_new_process": True,
        "replay_score": replay_evidence["score"],
        "numeric": numeric,
        "history": inspect_run(reopened, "model-smoke"),
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
