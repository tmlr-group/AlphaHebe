"""Private worker composing Diana sampling and native SFT/GRPO training."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.cuda_devices import cuda_devices
from alphahebe.artifacts.model import CheckpointFile
from alphahebe.backends.verl.runtime.distributed import (
    DistributedTraining,
    portable_implementation,
    validate_worker_proof,
)
from alphahebe.backends.verl.runtime.provenance import preflight_training, verify_runtime
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.diana.training.batch_sampling import DianaTrainingSampler
from alphahebe.optimization.lifecycle.contracts.sampling import TrainingBatch
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest, TrainingCost
from alphahebe.optimization.methods.model.sft.selection import SFTDataset


def run_job(body: dict) -> None:
    started = time.monotonic()
    keys = {"schema", "job_id", "request", "training_envelope", "output_dir", "harness"}
    distributed = None
    if body.get("schema") == "alphahebe.training-job.v3":
        keys.update({"distributed", "implementation"})
        distributed = DistributedTraining.from_dict(body["distributed"])
    elif body.get("schema") != "alphahebe.training-job.v2":
        raise ValueError("unsupported training job envelope")
    if set(body) != keys:
        raise ValueError("unsupported training job envelope")
    runtime = verify_runtime()
    if (
        distributed is not None
        and portable_implementation(runtime["implementation"]) != body["implementation"]
    ):
        raise ValueError("distributed worker differs from the submitting implementation")
    request = ModelTrainingRequest.from_dict(body["request"])
    envelope = EvaluationEnvelope(**body["training_envelope"])
    if envelope.credential_env:
        raise ValueError("training worker does not accept injected credentials")
    output = Path(body["output_dir"])
    if not output.is_absolute() or output.resolve() != Path.cwd().resolve():
        raise ValueError("training worker must run in its explicitly owned output directory")
    native_output = output / "native"
    if distributed is not None:
        distributed.validate_algorithm(request.algorithm)
        distributed.validate_path(output)
        distributed.validate_path(request.checkpoint.directory)
    common = {
        "checkpoint": asdict(request.checkpoint),
        "output_dir": str(native_output),
        "total_steps": request.total_steps,
        "learning_rate": request.learning_rate,
        "micro_batch_size": request.micro_batch_size,
    }
    plan = request.sampling
    selection_identity = None
    harness = ModelHarnessConfig(**body["harness"]) if body["harness"] is not None else None
    preflight_training(request.algorithm, lora=request.lora is not None)
    if request.algorithm == "sft":
        if body["harness"] is None:
            raise ValueError("SFT requires an explicit Diana harness configuration")
        training = harness.envelope(envelope)
        material = DianaAgentConfigCodec().dump(harness.bind(request.checkpoint, device="cuda"))
        batch = DianaTrainingSampler(output / "sampling", training).sample(
            material, plan, algorithm="sft"
        )
        if any(
            len(turn.prompt_token_ids) > request.max_prompt_tokens
            for sample in batch.samples
            for turn in sample.turns
        ):
            raise ValueError("sampled SFT prompt exceeds the requested bound")
        (output / "source-batch.json").write_bytes(canonical_bytes(batch.to_dict()))
        sampling_paths = [output / "source-batch.json"]
        dataset = SFTDataset(
            batch,
            request.data_selection,
            hashlib.sha256(canonical_bytes(training.public_identity())).hexdigest(),
        )
        (output / "selection.json").write_bytes(canonical_bytes(dataset.manifest))
        dataset.require_trainable()
        selected_turns = sum(len(sample.turns) for sample in dataset.samples)
        if selected_turns % request.micro_batch_size:
            raise ValueError(
                "selected SFT turn count must divide into microbatches without dropping rows"
            )
        content = canonical_bytes(dataset.to_dict())
        data_path = output / "batch.json"
        data_path.write_bytes(content)
        data_digests = [hashlib.sha256(content).hexdigest()]
        selection_identity = {
            "manifest_sha256": hashlib.sha256(canonical_bytes(dataset.manifest)).hexdigest(),
            "selected_digest": dataset.manifest["selected_digest"],
            "source_batch_digest": dataset.manifest["source_batch_digest"],
            "selected_count": dataset.manifest["selected_count"],
        }
        native_request = {
            **common,
            "batch_path": str(data_path),
            "batch_sha256": data_digests[0],
            "batch_size": selected_turns,
            "max_sequence_length": request.max_prompt_tokens + plan.max_new_tokens,
            "seed": plan.seed,
            "lora": list(request.lora) if request.lora is not None else None,
        }
        path = output / "native-request.json"
        path.write_bytes(canonical_bytes(native_request))
        # One torchrun process per GPU the outer runner pinned for this job.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        processes = str(len(cuda_devices(visible)))
        # Inherit the outer process group. Cancellation belongs to jobs.py;
        # this child is not a second detached training service.
        if distributed is None:
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={processes}",
                "-m",
                "alphahebe.backends.verl.offline.sft",
                str(path),
            ]
        else:
            topology_path = output / "distributed.json"
            topology_path.write_bytes(canonical_bytes(distributed.to_dict()))
            command = [
                *distributed.sft_launcher,
                sys.executable,
                "-m",
                "alphahebe.backends.verl.runtime.sft_node",
                str(path),
                str(topology_path),
            ]
        subprocess.run(command, check=True)
        native = json.loads((native_output / "result.json").read_text())
        checkpoints = [{"step": request.total_steps, "checkpoint": native["checkpoint"]}]
    else:
        from alphahebe.backends.verl.on_policy.grpo import run_request

        method = request.algorithm
        settings = (
            {} if method == "grpo" else {"algorithm": method, method: request.to_dict()[method]}
        )
        native_request = {
            **common,
            **settings,
            "sampling_plan": asdict(plan),
            "training_envelope": asdict(envelope),
            "max_prompt_tokens": request.max_prompt_tokens,
            "max_rollout_logprob_error": request.max_rollout_logprob_error,
            "replay_rollout_routes": request.replay_rollout_routes,
            "harness": asdict(harness) if harness is not None else None,
            "lora": list(request.lora) if request.lora is not None else None,
        }
        native = (
            run_request(native_request)
            if distributed is None
            else run_request(native_request, distributed=distributed)
        )
        checkpoints = [
            {
                "step": step,
                "checkpoint": json.loads(
                    (native_output / "models" / f"step-{step}.json").read_text()
                ),
            }
            for step in range(1, request.total_steps + 1)
        ]
        data_digests = []
        sampling_paths = []
        for item in native["rounds"]:
            round_dir = native_output / "sampling" / f"step-{item['step']}"
            captures = (
                item["captures"]
                if request.codapo is not None
                else [{"batch_path": "batch.json", "batch_sha256": item["batch_sha256"]}]
            )
            for capture in captures:
                data_digests.append(capture["batch_sha256"])
                sampling_paths.append(round_dir / capture["batch_path"])
    if (
        native["status"] != "complete"
        or native["algorithm"] != request.algorithm
        or native["completed_steps"] != request.total_steps
        or native["parent_policy"] != asdict(request.checkpoint.policy)
    ):
        raise ValueError("native trainer did not complete the bound request")
    request.checkpoint.resolve_directory()
    retained_paths = [
        output / "job.json",
        native_output / "request.json",
        native_output / "resolved-config.yaml",
        native_output / "result.json",
    ]
    retained_paths.extend(
        [output / "batch.json", output / "source-batch.json", output / "selection.json"]
        if request.algorithm == "sft"
        else [
            path
            for step in range(1, request.total_steps + 1)
            for path in (
                native_output / "sampling" / f"step-{step}" / "identity.json",
                native_output / f"numeric-step-{step}.npz",
            )
        ]
    )
    if request.algorithm != "sft":
        retained_paths.extend(sampling_paths)
    if distributed is not None:
        validate_worker_proof(distributed, native["runtime"].get("distributed"))
        retained_paths.append(native_output / "distributed-workers.json")
        if request.algorithm != "sft":
            retained_paths.append(native_output / "ray-runtime.json")
    if request.algorithm == "rewardflow":
        retained_paths.extend(path.parent / "rewardflow.json" for path in sampling_paths)
    retained = [
        asdict(
            CheckpointFile(
                path.relative_to(output).as_posix(),
                path.stat().st_size,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        for path in retained_paths
    ]
    cost = _sampling_cost(sampling_paths)
    receipt = {
        "schema": "alphahebe.training-receipt.v2",
        "job_id": body["job_id"],
        "request_digest": request.digest,
        "status": "complete",
        "cost": asdict(TrainingCost(**cost, wall_seconds=time.monotonic() - started)),
        "training_identity": envelope.public_identity(),
        "training_data_digests": data_digests,
        "checkpoints": checkpoints,
        "runtime": native["runtime"],
        "retained_files": retained,
        "selection": selection_identity,
        "harness_digest": harness.digest if harness is not None else None,
        "native_result_sha256": hashlib.sha256(
            (native_output / "result.json").read_bytes()
        ).hexdigest(),
    }
    if distributed is not None:
        receipt.update(
            schema="alphahebe.training-receipt.v3",
            distributed=native["runtime"]["distributed"],
        )
    with (output / "receipt.json").open("xb") as target:
        target.write(canonical_bytes(receipt))


def _sampling_cost(paths: list[Path]) -> dict[str, int]:
    """Count actual calls before SFT filtering, or across all GRPO rounds."""
    prompt_tokens = completion_tokens = model_calls = 0
    for path in paths:
        batch = TrainingBatch.from_dict(json.loads(path.read_bytes()))
        for sample in batch.samples:
            for turn in sample.turns:
                prompt_tokens += len(turn.prompt_token_ids)
                completion_tokens += len(turn.response_token_ids)
                model_calls += 1
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "model_calls": model_calls,
    }


def _cancel(signum, frame):
    raise KeyboardInterrupt("training job cancellation requested")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _cancel)
    run_job(json.loads(Path(sys.argv[1]).read_text()))
