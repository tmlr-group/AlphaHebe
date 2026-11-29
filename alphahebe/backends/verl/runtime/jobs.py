"""Launch one bounded optional training process, retaining its verifiable receipt."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

from alphacore.execution.owned_process import run_process_group

from alphahebe._internal.cuda_devices import cuda_devices
from alphahebe.artifacts.model import CheckpointFile, ModelCheckpoint
from alphahebe.backends.verl.runtime.distributed import (
    DistributedTraining,
    portable_implementation,
    validate_worker_proof,
)
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelTrainingRequest,
    ModelTrainingResult,
    TrainingCheckpoint,
    TrainingCost,
)

logger = logging.getLogger(__name__)


def _cleanup_sampling(output: Path, harness: ModelHarnessConfig) -> None:
    if harness.name in {"hebe_pi", "hebe_deepseek"}:
        from alphahebe.integrations.diana._internal.native_training import cleanup_execution

        cleanup, receipt = cleanup_execution, "native-execution.json"
    elif harness.name == "hebe_opencode":
        from alphahebe.integrations.diana.models.opencode_worker import cleanup_worker

        cleanup, receipt = cleanup_worker, "opencode-worker.json"
    else:
        return

    first_error = None
    for lease in sorted((output / "native" / "sampling").glob(f"step-*/**/{receipt}")):
        try:
            cleanup(lease.parent)
        except Exception as error:
            logger.exception("Could not reclaim training worker for %s", lease.parent)
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


class VerlTrainingBackend:
    """The core process need not install or import torch, Ray or verl."""

    def __init__(
        self,
        python: str | Path,
        output_root: str | Path,
        training_envelope: EvaluationEnvelope,
        *,
        gpu: str,
        harness: ModelHarnessConfig | None = None,
        timeout_seconds: float = 1800,
        library_path: str | None = None,
        allocator_strategy: str = "default",
        distributed: DistributedTraining | None = None,
    ):
        self.python = Path(python).absolute()
        if not self.python.is_file() or not os.access(self.python, os.X_OK):
            raise ValueError("training python must be an installed executable")
        cuda_devices(gpu)
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("training timeout must be positive and finite")
        if training_envelope.credential_env:
            raise ValueError("local model training does not accept credential injection")
        if type(allocator_strategy) is not str or allocator_strategy not in {
            "default",
            "expandable_segments",
        }:
            raise ValueError("unsupported torch allocator strategy")
        self.root = Path(output_root).absolute()
        self.envelope = training_envelope
        self.gpu = gpu
        self.timeout = timeout_seconds
        self.library_path = library_path
        self.allocator_strategy = allocator_strategy
        if distributed is not None and not isinstance(distributed, DistributedTraining):
            raise TypeError("distributed must be a DistributedTraining topology")
        if distributed is not None:
            if len(cuda_devices(gpu)) != distributed.gpus_per_node:
                raise ValueError("driver GPU binding must match distributed gpus_per_node")
            distributed.validate_path(self.root)
        self.distributed = distributed
        if harness is not None and not isinstance(harness, ModelHarnessConfig):
            raise TypeError("harness must be a ModelHarnessConfig")
        self.harness = harness

    @property
    def public_identity(self) -> dict:
        identity = {
            "provider": "verl",
            "interface": "alphahebe.training-job.v2",
            "python": str(self.python),
            "gpu": self.gpu,
            "timeout_seconds": self.timeout,
            "library_path": self.library_path,
            "allocator_strategy": self.allocator_strategy,
            "training": self.envelope.public_identity(),
            "harness_digest": self.harness.digest if self.harness is not None else None,
        }
        if self.distributed is not None:
            from alphahebe.runs.provenance import implementation_identity

            identity.update(
                interface="alphahebe.training-job.v3",
                distributed=self.distributed.to_dict(),
                implementation=portable_implementation(implementation_identity()),
            )
        return identity

    def validate_request(self, request: ModelTrainingRequest) -> None:
        """Check recipe/harness compatibility without starting a training process."""
        request.checkpoint.resolve_directory()
        if self.distributed is not None:
            self.distributed.validate_algorithm(request.algorithm)
            self.distributed.validate_path(request.checkpoint.directory)
        if request.opd is not None:
            request.opd.teacher.resolve_directory()
        if request.algorithm == "sft" and self.harness is None:
            raise ValueError("SFT requires an explicit Diana harness configuration")
        if request.algorithm == "rewardflow" and self.harness is not None:
            if self.harness.version != "1" or self.harness.name in {
                "hebe_opencode",
                "hebe_pi",
                "hebe_deepseek",
            }:
                raise ValueError(
                    "RewardFlow tool training requires a Diana state-transition adapter"
                )
        if (
            request.algorithm in {"grpo", "codapo", "opd"}
            and self.harness is not None
            and (
                self.harness.name not in {"hebe_opencode", "hebe_pi", "hebe_deepseek"}
                or self.harness.version != "1"
            )
        ):
            raise ValueError("GRPO requires a supported native-token sampling adapter")

    def train(self, request: ModelTrainingRequest, *, job_id: str) -> ModelTrainingResult:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", job_id):
            raise ValueError("training job ID must be a safe label")
        self.validate_request(request)
        output = self.root / job_id
        if output.resolve().is_relative_to(Path(request.checkpoint.directory).resolve()):
            raise ValueError("training must not write into its baseline model")
        if request.opd is not None and output.resolve().is_relative_to(
            Path(request.opd.teacher.directory).resolve()
        ):
            raise ValueError("training must not write into its teacher model")
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
        body = {
            "schema": "alphahebe.training-job.v2",
            "job_id": job_id,
            "request": request.to_dict(),
            "training_envelope": asdict(self.envelope),
            "output_dir": str(output),
            "harness": asdict(self.harness) if self.harness is not None else None,
        }
        if self.distributed is not None:
            from alphahebe.runs.provenance import implementation_identity

            body.update(
                schema="alphahebe.training-job.v3",
                distributed=self.distributed.to_dict(),
                implementation=portable_implementation(implementation_identity()),
            )
        path = output / "job.json"
        path.write_bytes(canonical_bytes(body))
        env = {
            key: value
            for key, value in os.environ.items()
            if key in {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"}
        }
        env.update(
            {"CUDA_VISIBLE_DEVICES": self.gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        )
        if self.distributed is not None:
            env.update(self.distributed.communication_env)
        env["PATH"] = os.pathsep.join((str(self.python.parent), env.get("PATH", os.defpath)))
        if self.library_path is not None:
            env["LD_LIBRARY_PATH"] = self.library_path
        if self.allocator_strategy == "expandable_segments":
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

        def record_process(pid):
            (output / "process.json").write_text(
                json.dumps({"pid": pid, "job_id": job_id, "request_digest": request.digest})
            )

        with (output / "job.log").open("xb") as log:
            training_failed = False
            try:
                completed = run_process_group(
                    [
                        str(self.python),
                        "-m",
                        "alphahebe.backends.verl.runtime.job_worker",
                        str(path),
                    ],
                    cwd=output,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=self.timeout,
                    terminate_grace=10,
                    cleanup_timeout=30,
                    on_spawn=record_process,
                )
                if completed.returncode != 0:
                    raise RuntimeError(f"training job failed; inspect private log in {output}")
            except BaseException:
                training_failed = True
                raise
            finally:
                if request.algorithm != "sft" and self.harness is not None:
                    # Also reclaim after process cleanup failure, when the Ray
                    # driver's collector finally could not run its owned cleanup.
                    try:
                        _cleanup_sampling(output, self.harness)
                    except Exception:
                        if not training_failed:
                            raise
        receipt_path = output / "receipt.json"
        content = receipt_path.read_bytes()
        receipt = json.loads(content)
        expected_schema = (
            "alphahebe.training-receipt.v3"
            if self.distributed is not None
            else "alphahebe.training-receipt.v2"
        )
        if receipt.get("schema") != expected_schema:
            raise ValueError("unsupported training receipt schema")
        if self.distributed is not None:
            validate_worker_proof(
                self.distributed,
                receipt.get("distributed"),
                expected_implementation=body["implementation"],
            )
        if (
            receipt["job_id"] != job_id
            or receipt["request_digest"] != request.digest
            or receipt["status"] != "complete"
        ):
            raise ValueError("training receipt identity/status mismatch")
        if canonical_bytes(receipt["training_identity"]) != canonical_bytes(
            self.envelope.public_identity()
        ):
            raise ValueError("training receipt used a different sampling/scoring envelope")
        if receipt["harness_digest"] != (self.harness.digest if self.harness is not None else None):
            raise ValueError("training receipt used a different harness")
        result = ModelTrainingResult(
            request.digest,
            tuple(
                TrainingCheckpoint(item["step"], ModelCheckpoint.from_dict(item["checkpoint"]))
                for item in receipt["checkpoints"]
            ),
            str(receipt_path),
            hashlib.sha256(content).hexdigest(),
            {
                "runtime": receipt["runtime"],
                "training_identity": receipt["training_identity"],
                "training_data_digests": receipt["training_data_digests"],
                "selection": receipt.get("selection"),
                "harness_digest": receipt["harness_digest"],
            },
            tuple(CheckpointFile(**item) for item in receipt["retained_files"]),
            cost=TrainingCost(**receipt.get("cost", {})),
        )
        # A worker receipt crosses the publication boundary. Authenticate the new
        # weights here once before handing the version to runtime consumers.
        result.verify(request)
        return result
