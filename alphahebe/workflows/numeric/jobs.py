"""Durable, bounded execution of the explicitly admitted standalone numeric job."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

from alphacore.storage import FileLease, LeaseBusyError, read_bytes

from alphahebe._internal.bindings import factory_identity
from alphahebe._internal.json_file import digest
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig
from alphahebe.runs import JobRecord, RunRepository
from alphahebe.runs.jobs import TERMINAL_JOB_STATES
from alphahebe.runs.provenance import implementation_identity
from alphahebe.workflows.numeric._internal.publication import parent_configuration
from alphahebe.workflows.numeric.objective import fixed_recipe


class NumericJobs:
    """One initial dispatch per reservation; reads/cancellation never launch work.

    The detached supervisor may finish after the submitting Python process exits.
    Missing acknowledgement or receipt remains uncertain. Only this numeric
    profile's owned process group is covered; no trainer continuation, remote
    model-server cleanup or arbitrary native-resource cleanup is implied.
    """

    def __init__(self, repository: RunRepository, root: Path) -> None:
        self.repository = repository
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _directory(self, job_id: str) -> Path:
        return self.root / hashlib.sha256(job_id.encode()).hexdigest()

    def submit(
        self,
        *,
        job_id: str,
        run_id: str,
        request_digest: str,
        plan_digest: str,
        optimizer: PiOptimizerConfig | ChatOptimizerConfig,
        initial_x=0,
        seed=0,
        timeout_seconds=600,
        parent_version_id: str | None = None,
        _session_factory: str | None = None,
    ) -> JobRecord:
        """Reserve before launch; the optional session factory is a bound test seam."""
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 600
        ):
            raise ValueError("numeric job timeout must be finite and at most 600 seconds")
        directory = self._directory(job_id)
        config = fixed_recipe(
            optimizer, output=directory / "execution", run_id=job_id, initial_x=initial_x, seed=seed
        )
        if parent_version_id is not None:
            _, parent = parent_configuration(self.repository, run_id, parent_version_id)
            if parent["config"]["x"] != initial_x:
                raise ValueError("numeric initial configuration differs from the bound parent")
        inputs = {
            "schema": "alphahebe.numeric-job.v1",
            "directory": str(directory),
            "configuration": config.identity,
            "timeout_seconds": timeout_seconds,
            "session_factory": factory_identity(_session_factory) if _session_factory else None,
            "parent_version_id": parent_version_id,
        }
        identity = implementation_identity()
        reservation = self.repository.reserve_job(
            job_id=job_id,
            run_id=run_id,
            request_digest=request_digest,
            plan_digest=plan_digest,
            inputs=inputs,
            implementation=identity,
        )
        if not reservation.created:
            return self.status(job_id)
        dispatch_id = uuid.uuid4().hex
        try:
            directory.mkdir(mode=0o700)
            self.repository.record_job_dispatch(job_id, dispatch_id, implementation=identity)
            with (directory / "supervisor.log").open("xb") as log:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-m",
                        "alphahebe.workflows.numeric._internal.job_worker",
                        "supervise",
                        str(self.repository.root),
                        job_id,
                        dispatch_id,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    cwd=directory,
                    start_new_session=True,
                )
            # Reap our direct child when this caller remains alive. Its own
            # bounded supervision is independent of this daemon waiter.
            threading.Thread(target=process.wait, daemon=True).start()
        except BaseException as exc:
            try:
                job = self.repository.get_job(job_id)
                self.repository.record_job_uncertain(
                    job_id,
                    dispatch_id=job.dispatch_id,
                    error="Initial dispatch did not return a confirmed completion receipt",
                )
            except Exception as secondary:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"Recording uncertainty also failed: {type(secondary).__name__}")
            raise
        return self.repository.get_job(job_id)

    def status(self, job_id: str) -> JobRecord:
        """Read the durable state; ``running`` denotes dispatch, not live cleanup proof."""
        job = self.repository.get_job(job_id)
        directory = self._directory(job_id)
        if str(directory) != job.inputs.get("directory"):
            raise ValueError("job belongs to another execution root")
        return job

    def reconcile(self, job_id: str) -> JobRecord:
        """Retain uncertainty after lost ownership, without acquiring a new dispatch."""
        job = self.status(job_id)
        if job.state in TERMINAL_JOB_STATES:
            return job
        directory = self._directory(job_id)
        acknowledgement = directory / "owner.json"
        if acknowledgement.exists():
            if json.loads(read_bytes(directory, "owner.json", limit=4096)) != {
                "dispatch_id": job.dispatch_id
            }:
                raise ValueError("numeric owner acknowledgement differs from its reservation")
            try:
                with FileLease.acquire(directory / "owner.lock"):
                    pass
            except LeaseBusyError:
                return job
        # An absent owner is not proof that an effect never ran or was cleaned.
        # The initial supervisor may still be acquiring its lease; only its
        # original dispatch identity can later finish this same reservation.
        return self.repository.record_job_uncertain(
            job_id,
            dispatch_id=job.dispatch_id,
            error="No active acknowledged owner or terminal receipt; reconciliation required",
        )

    def cancel(self, job_id: str) -> JobRecord:
        """Only the original live supervisor consumes this durable intent."""
        self.status(job_id)
        return self.repository.request_job_cancel(job_id)

    def result(self, job_id: str) -> dict:
        """Verify original output bytes without dispatching or resuming an optimizer."""
        job = self.status(job_id)
        if job.state != "succeeded":
            raise RuntimeError("job has no completed numeric execution receipt")
        receipt = json.loads(json.dumps(asdict(job)["receipt"]))
        output = Path(job.inputs["directory"]) / "execution"
        for name, expected in receipt["files"].items():
            content = read_bytes(output, name, limit=16 * 1024 * 1024)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("numeric execution receipt bytes changed")
        if digest(receipt["result"]) != receipt["result_digest"]:
            raise ValueError("numeric execution result digest changed")
        if "publication" in receipt:
            for name in ("parent", "selected"):
                row = receipt["publication"][name]
                version, candidate = parent_configuration(
                    self.repository, job.run_id, row["version_id"]
                )
                if version.artifact_digest != row["artifact_digest"]:
                    raise ValueError("numeric published artifact identity changed")
        return receipt
