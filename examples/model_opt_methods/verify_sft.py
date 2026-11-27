"""Real single-GPU Apollo SFT smoke using a tiny locally created model.

Requires the isolated training environment and an explicitly selected free GPU:
    CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_sft.py /absolute/new/output
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from verify_sampling import create_tiny_checkpoint

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.runtime.provenance import verify_runtime
from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.diana.training.batch_sampling import DianaTrainingSampler
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection


def main():
    if "CUDA_VISIBLE_DEVICES" not in os.environ or torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one free GPU explicitly for the offline smoke")
    verify_runtime()
    output = Path(sys.argv[1]).absolute()
    output.mkdir(parents=True, exist_ok=False)
    baseline = create_tiny_checkpoint(output / "baseline")
    plan = SamplingPlan("sft-data", baseline.policy, ("train-red", "train-blue"), 2, 4, 1.0, 23)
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
        imports=("alphahebe.integrations.diana.models.harness",),
        timeout_seconds=180,
    )

    def payload(checkpoint):
        return DianaAgentConfigCodec().dump(
            {
                "name": "hebe_local_model",
                "version": "1",
                "config": {"checkpoint": asdict(checkpoint)},
            }
        )

    batch = DianaTrainingSampler(output / "private-training", training).sample(
        payload(baseline), plan, algorithm="sft"
    )
    dataset = SFTDataset(
        batch,
        SFTSelection("all_valid"),
        hashlib.sha256(canonical_bytes(training.public_identity())).hexdigest(),
    )
    data = canonical_bytes(dataset.to_dict())
    batch_path = output / "authorized-batch.json"
    batch_path.write_bytes(data)
    request = {
        "checkpoint": asdict(baseline),
        "batch_path": str(batch_path),
        "batch_sha256": hashlib.sha256(data).hexdigest(),
        "output_dir": str(output / "sft-job"),
        "total_steps": 2,
        "learning_rate": 0.001,
        "batch_size": 4,
        "micro_batch_size": 2,
        "max_sequence_length": 64,
        "seed": 23,
        "lora": None,
    }
    request_path = output / "request.json"
    request_path.write_text(json.dumps(request))
    with (output / "training.log").open("x") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node="
                f"{max(1, len(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')))}",
                "-m",
                "alphahebe.backends.verl.offline.sft",
                str(request_path),
            ],
            cwd=output,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            if process.wait(timeout=600) != 0:
                raise RuntimeError(f"native SFT failed; inspect {output / 'training.log'}")
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    result = json.loads((output / "sft-job/result.json").read_text())
    candidate = ModelCheckpoint.from_dict(result["checkpoint"])
    before, _ = load_checkpoint(baseline)
    after, _ = load_checkpoint(candidate)
    changes = [
        (after.state_dict()[key].float() - value.float()).abs().max().item()
        for key, value in before.state_dict().items()
    ]
    assert max(changes) > 0, "trainer returned without changing actual model parameters"
    heldout = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "task_retries": 0,
            "benchmark_config": {
                "problems": [
                    {"id": "heldout-color", "problem": "choose color", "answer": "blue"},
                ]
            },
        },
        imports=("alphahebe.integrations.diana.models.harness",),
        public_metadata_keys=("sample_index",),
        timeout_seconds=180,
    )
    # Independent data plus fresh processes attest that both actual checkpoints load.
    evaluations = {}
    for label, checkpoint in (("baseline", baseline), ("candidate", candidate)):
        evaluation_plan = SamplingPlan(
            "heldout-reload", checkpoint.policy, ("heldout-color",), 1, 4, 1.0, 41
        )
        material = DianaAgentConfigCodec().load(payload(checkpoint))
        material["config"]["hebe_sampling"] = asdict(evaluation_plan)
        evidence = DianaExecutor(output / ("private-heldout-" + label), heldout).execute(
            DianaAgentConfigCodec().dump(material),
            candidate_id=label,
        )
        assert evidence.status == "complete", "Diana failed to reload a checkpoint"
        evaluations[label] = evidence.score
    report = {
        "status": "passed",
        "algorithm": "sft",
        "completed_steps": result["completed_steps"],
        "maximum_parameter_change": max(changes),
        "diana_checkpoint_reload": True,
        "native_metrics": result["metrics"],
        "heldout_rewards": evaluations,
        "runtime": result["runtime"],
        "baseline_policy": asdict(baseline.policy),
        "candidate_policy": asdict(candidate.policy),
        "scope": "numeric SFT and independent reload; durable promotion lifecycle is separate",
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
