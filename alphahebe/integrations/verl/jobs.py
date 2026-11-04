"""Launch one bounded optional training process, retaining its verifiable receipt."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import subprocess
from dataclasses import asdict
from pathlib import Path

from alphahebe.artifacts.model import CheckpointFile, ModelCheckpoint
from alphahebe.integrations.diana.artifacts import canonical_bytes
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.search.model.training import (
    ModelTrainingRequest,
    ModelTrainingResult,
    TrainingCheckpoint,
    TrainingCost,
)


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
    ):
        self.python = Path(python).absolute()
        if not self.python.is_file() or not os.access(self.python, os.X_OK):
            raise ValueError("training python must be an installed executable")
        if (
            not isinstance(gpu, str)
            or not re.fullmatch(r"[0-9]+(,[0-9]+)*", gpu)
            or len(set(gpu.split(","))) != len(gpu.split(","))
        ):
            raise ValueError("explicitly select unique physical GPU indices")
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
        if harness is not None and not isinstance(harness, ModelHarnessConfig):
            raise TypeError("harness must be a ModelHarnessConfig")
        self.harness = harness

    @property
    def public_identity(self) -> dict:
        return {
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

    def validate_request(self, request: ModelTrainingRequest) -> None:
        """Check recipe/harness compatibility without starting a training process."""
        request.checkpoint.verify()
        if request.algorithm == "sft" and self.harness is None:
            raise ValueError("SFT requires an explicit Diana harness configuration")
        if (
            request.algorithm == "grpo"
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
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
        body = {
            "schema": "alphahebe.training-job.v2",
            "job_id": job_id,
            "request": asdict(request),
            "training_envelope": asdict(self.envelope),
            "output_dir": str(output),
            "harness": asdict(self.harness) if self.harness is not None else None,
        }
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
        if self.library_path is not None:
            env["LD_LIBRARY_PATH"] = self.library_path
        if self.allocator_strategy == "expandable_segments":
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        with (output / "job.log").open("xb") as log:
            process = subprocess.Popen(
                [str(self.python), "-m", "alphahebe.integrations.verl.job_worker", str(path)],
                cwd=output,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                (output / "process.json").write_text(
                    json.dumps(
                        {"pid": process.pid, "job_id": job_id, "request_digest": request.digest}
                    )
                )
                if process.wait(timeout=self.timeout) != 0:
                    raise RuntimeError(f"training job failed; inspect private log in {output}")
            finally:
                # TERM allows nested Diana workers and Ray shutdown to run their
                # owned cleanup before the bounded hard-kill fallback.
                try:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            pass
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                finally:
                    if request.algorithm == "grpo" and self.harness is not None:
                        # Also reclaim after outer timeout or process cleanup failure,
                        # when the Ray driver's collector finally could not run.
                        if self.harness.name in {"hebe_pi", "hebe_deepseek"}:
                            from alphahebe.integrations.diana._internal.native_training import (
                                cleanup_execution,
                            )

                            for lease in (output / "native" / "sampling").glob(
                                "step-*/native-execution.json"
                            ):
                                cleanup_execution(lease.parent)
                        else:
                            from alphahebe.integrations.diana.opencode_worker import cleanup_worker

                            for lease in (output / "native" / "sampling").glob(
                                "step-*/opencode-worker.json"
                            ):
                                cleanup_worker(lease.parent)
        receipt_path = output / "receipt.json"
        content = receipt_path.read_bytes()
        receipt = json.loads(content)
        if receipt.get("schema") != "alphahebe.training-receipt.v2":
            raise ValueError("unsupported training receipt schema")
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
        result.verify(request)
        return result
