"""Real offline OpenCode → selected multi-turn tokens → Apollo SFT → Diana replay.

Use a new output directory, an existing local Qwen3 checkpoint, a tested vLLM
Python environment, and an immutable local Diana-compatible OpenCode image.
Select one idle GPU with CUDA_VISIBLE_DEVICES before launching this bounded test.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.offline.sft_dataset import NativeTokenDataset
from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.integrations.bindings.huggingface import capture_checkpoint, load_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.models.evaluation import DianaModelEvaluator
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TrainingBatch
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from alphahebe.optimization.lifecycle.model import ModelOptimizationController
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection
from alphahebe.runs import RunRepository


def verify_multiturn_results(directory, expected_runs):
    """A successful final answer alone does not establish post-training tool use."""
    paths = sorted(directory.glob("*/result.json"))
    assert len(paths) == expected_runs, "Missing independent execution evidence"
    counts = []
    for path in paths:
        result = json.loads(path.read_text())
        for record in result["records"]:
            capture = record["metadata"]["hebe_training"]
            assert capture["trajectory_complete"] is True
            count = len(capture["turns"])
            assert count >= 2, "Checkpoint reload answered without multi-turn tool execution"
            counts.append(count)
    return counts


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inference-python", required=True)
    parser.add_argument("--inference-library-path")
    parser.add_argument("--controller-image", required=True)
    args = parser.parse_args()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    output = args.output.absolute()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    # Materialize cached symlinks into a separately owned attested checkpoint.
    shutil.copytree(args.model, output / "baseline", symlinks=False)
    baseline = capture_checkpoint(output / "baseline")
    harness = ModelHarnessConfig(
        "hebe_opencode",
        config={
            "inference_python": args.inference_python,
            "inference_library_path": args.inference_library_path,
            "controller_image": args.controller_image,
            "max_model_len": 8192,
            "max_model_calls": 8,
            "timeout": 180,
            "startup_timeout": 240,
            "system_prompt": (
                "Use the bash tool to execute the requested calculation. Use its real output. "
                "Work only in the task directory and do not access the network. "
                "End with only the integer answer in \\boxed{}."
            ),
        },
    )

    def envelope(task_id, numbers, answer):
        return EvaluationEnvelope(
            {
                "benchmark_name": "custom",
                "scorer_name": "numeric",
                "task_retries": 0,
                "max_concurrent": 1,
                "benchmark_config": {
                    "problems": [
                        {
                            "id": task_id,
                            "problem": (
                                "First use the bash tool to execute this command: "
                                f"python3 -c 'print(sum(x*x for x in {numbers}))'. "
                                "Wait for the actual tool result, then give the result. "
                                "Do not answer without executing the tool."
                            ),
                            "answer": str(answer),
                        }
                    ]
                },
            },
            timeout_seconds=600,
        )

    training = envelope("train-squares", [7, 11, 13], 339)
    heldout = envelope("heldout-squares", [2, 3, 5], 38)
    settings = dict(
        task_ids=("heldout-squares",),
        max_new_tokens=512,
        temperature=0.1,
        seed=41,
        device="cuda",
        harness=harness,
    )
    repository = RunRepository(output / "history", protected_access_token="local-multiturn-test")
    evaluator = DianaModelEvaluator(repository, output / "private-evaluation", heldout, **settings)
    trainer = VerlTrainingBackend(
        sys.executable,
        output / "jobs",
        training,
        gpu=gpu,
        harness=harness,
        timeout_seconds=1500,
        library_path=os.environ.get("LD_LIBRARY_PATH"),
    )
    request = ModelTrainingRequest(
        "sft",
        baseline,
        SamplingPlan("opencode-sft", baseline.policy, ("train-squares",), 1, 512, 0.1, 23),
        2,
        1e-5,
        1,
        7680,
        data_selection=SFTSelection("success_only"),
    )
    print("Starting real multi-turn sampling and two SFT updates", flush=True)
    result = ModelOptimizationController(repository, trainer, evaluator).run(
        "opencode-sft", request
    )
    job = output / "jobs" / result.training_execution_id
    source = TrainingBatch.from_dict(json.loads((job / "source-batch.json").read_text()))
    selected = SFTDataset.from_dict(json.loads((job / "batch.json").read_text()))
    assert all(len(sample.turns) >= 2 for sample in source.samples), "Not a multi-turn run"
    before, tokenizer = load_checkpoint(baseline)
    rows = NativeTokenDataset(
        str(job / "batch.json"),
        tokenizer,
        SimpleNamespace(pad_mode="no_padding", truncation="error", max_length=8192),
    )
    turns = [turn for sample in selected.samples for turn in sample.turns]
    for row, turn in zip(rows, turns, strict=True):
        assert row["input_ids"].tolist() == list(turn.prompt_token_ids + turn.response_token_ids)
        assert row["loss_mask"].tolist() == [0] * len(turn.prompt_token_ids) + [1] * len(
            turn.response_token_ids
        )
    candidate = ModelCheckpoint.from_payload(
        repository.load_payload(result.candidate_versions[-1].version_id)
    )
    after, _ = load_checkpoint(candidate)
    delta = max(
        (after.state_dict()[key].float() - value.float()).abs().max().item()
        for key, value in before.state_dict().items()
    )
    assert delta > 0, "No actual model parameter changed"
    del before, after
    spec = output / "private-replay-spec.json"
    spec.write_text(
        json.dumps({"envelope": asdict(heldout), **{**settings, "harness": asdict(harness)}})
    )
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphahebe.integrations.diana.models.evaluation",
            str(repository.root),
            str(spec),
            str(output / "private-replay"),
            result.decision.candidate_execution_id,
            "fresh-multiturn-replay",
        ],
        # Do not let a source checkout shadow the installed package used above.
        cwd=output,
        check=False,
        capture_output=True,
        text=True,
        timeout=650,
    )
    (output / "replay.stdout.log").write_text(replay.stdout)
    (output / "replay.stderr.log").write_text(replay.stderr)
    replay.check_returncode()
    replay_result = json.loads(replay.stdout)
    assert replay_result["status"] == "complete"
    evaluation_turns = verify_multiturn_results(output / "private-evaluation", 2)
    replay_turns = verify_multiturn_results(output / "private-replay", 1)
    native = json.loads((job / "native/result.json").read_text())
    report = {
        "status": "passed",
        "algorithm": "sft",
        "harness": harness.name,
        "samples": len(source.samples),
        "selected": len(selected.samples),
        "model_turns": len(turns),
        "sft_rows": len(rows),
        "supervised_tokens": sum(sum(turn.response_mask) for turn in turns),
        "context_tokens_masked": sum(len(turn.prompt_token_ids) for turn in turns),
        "completed_steps": native["completed_steps"],
        "native_metrics": native["metrics"],
        "maximum_parameter_change": delta,
        "candidate_checkpoint": asdict(candidate),
        "decision": asdict(result.decision),
        "replay_score": replay_result["score"],
        "fresh_process_multiturn_replay": True,
        "evaluation_turn_counts": evaluation_turns,
        "replay_turn_counts": replay_turns,
        "scope": "Small real local-model SFT integration check, not a benchmark improvement claim",
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "candidate_checkpoint"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
