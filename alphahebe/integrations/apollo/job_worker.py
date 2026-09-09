"""Private worker composing Diana sampling and native SFT/GRPO training."""

from __future__ import annotations

import hashlib
import json
import signal
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

from alphahebe.artifacts.model import CheckpointFile
from alphahebe.integrations.apollo.provenance import verify_runtime
from alphahebe.integrations.diana.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.sampling import DianaTrainingSampler
from alphahebe.search.model.training import ModelTrainingRequest


def run_job(body: dict) -> None:
    if (
        set(body) != {"schema", "job_id", "request", "training_envelope", "output_dir"}
        or body["schema"] != "alphahebe.training-job.v1"
    ):
        raise ValueError("unsupported training job envelope")
    verify_runtime()
    request = ModelTrainingRequest.from_dict(body["request"])
    envelope = EvaluationEnvelope(**body["training_envelope"])
    if envelope.credential_env:
        raise ValueError("training worker does not accept injected credentials")
    output = Path(body["output_dir"])
    if not output.is_absolute() or output.resolve() != Path.cwd().resolve():
        raise ValueError("training worker must run in its explicitly owned output directory")
    native_output = output / "native"
    common = {
        "checkpoint": asdict(request.checkpoint),
        "output_dir": str(native_output),
        "total_steps": request.total_steps,
        "learning_rate": request.learning_rate,
        "micro_batch_size": request.micro_batch_size,
    }
    plan = request.sampling
    if request.algorithm == "sft":
        training = replace(
            envelope,
            imports=tuple(
                sorted(set(envelope.imports) | {"alphahebe.integrations.diana.model_harness"})
            ),
        )
        material = DianaAgentConfigCodec().dump(
            {
                "name": "hebe_local_model",
                "version": "1",
                "config": {"checkpoint": asdict(request.checkpoint), "device": "cuda"},
            }
        )
        batch = DianaTrainingSampler(output / "sampling", training).sample(
            material, plan, algorithm="sft"
        )
        if any(
            len(turn.prompt_token_ids) > request.max_prompt_tokens
            for sample in batch.samples
            for turn in sample.turns
        ):
            raise ValueError("sampled SFT prompt exceeds the requested bound")
        content = canonical_bytes(batch.to_dict())
        data_path = output / "batch.json"
        data_path.write_bytes(content)
        data_digests = [hashlib.sha256(content).hexdigest()]
        native_request = {
            **common,
            "batch_path": str(data_path),
            "batch_sha256": data_digests[0],
            "batch_size": len(batch.samples),
            "max_sequence_length": request.max_prompt_tokens + plan.max_new_tokens,
            "seed": plan.seed,
        }
        path = output / "native-request.json"
        path.write_bytes(canonical_bytes(native_request))
        # Inherit the outer process group. Cancellation belongs to jobs.py;
        # this child is not a second detached training service.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=1",
                "-m",
                "alphahebe.integrations.apollo.sft",
                str(path),
            ],
            check=True,
        )
        native = json.loads((native_output / "result.json").read_text())
        checkpoints = [{"step": request.total_steps, "checkpoint": native["checkpoint"]}]
    else:
        from alphahebe.integrations.apollo.grpo import run_request

        native = run_request(
            {
                **common,
                "sampling_plan": asdict(plan),
                "training_envelope": asdict(envelope),
                "max_prompt_tokens": request.max_prompt_tokens,
            }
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
        data_digests = [item["batch_sha256"] for item in native["rounds"]]
    if (
        native["status"] != "complete"
        or native["algorithm"] != request.algorithm
        or native["completed_steps"] != request.total_steps
        or native["parent_policy"] != asdict(request.checkpoint.policy)
    ):
        raise ValueError("native trainer did not complete the bound request")
    request.checkpoint.verify()
    retained_paths = [
        output / "job.json",
        native_output / "request.json",
        native_output / "resolved-config.yaml",
        native_output / "result.json",
    ]
    retained_paths.extend(
        [output / "batch.json"]
        if request.algorithm == "sft"
        else [
            native_output / "sampling" / f"step-{step}" / "batch.json"
            for step in range(1, request.total_steps + 1)
        ]
    )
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
    receipt = {
        "schema": "alphahebe.training-receipt.v1",
        "job_id": body["job_id"],
        "request_digest": request.digest,
        "status": "complete",
        "training_identity": envelope.public_identity(),
        "training_data_digests": data_digests,
        "checkpoints": checkpoints,
        "runtime": native["runtime"],
        "retained_files": retained,
        "native_result_sha256": hashlib.sha256(
            (native_output / "result.json").read_bytes()
        ).hexdigest(),
    }
    with (output / "receipt.json").open("xb") as target:
        target.write(canonical_bytes(receipt))


def _cancel(signum, frame):
    raise KeyboardInterrupt("training job cancellation requested")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _cancel)
    run_job(json.loads(Path(sys.argv[1]).read_text()))
