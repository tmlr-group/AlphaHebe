"""Bounded isolated AlphaDiana execution and narrow evidence projection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alphacore.execution.owned_process import run_process_group

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.immutable import freeze_mapping
from alphahebe.artifacts import ArtifactPayload, ArtifactVersion
from alphahebe.integrations.diana.benchmarks.ale_bench import require_bound_pi_ale_workspace
from alphahebe.integrations.diana.runtime.artifacts import (
    DianaAgentConfigCodec,
    canonical_bytes,
    reject_inline_secrets,
)
from alphahebe.integrations.diana.runtime.provenance import (
    implementation_identity,
    plugin_identity,
    verify_runtime,
)
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.runs import RunRepository

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_EXECUTION_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,255}$")


@dataclass(frozen=True)
class EvaluationEnvelope:
    """Evaluator-owned immutable inputs; never handed to an optimization method."""

    configuration: dict[str, Any]
    imports: tuple[str, ...] = ()
    public_metadata_keys: tuple[str, ...] = ()
    timeout_seconds: float | None = 120.0
    credential_env: dict[str, str] = field(default_factory=dict, repr=False)
    scorer_credential_env: dict[str, str] = field(default_factory=dict, repr=False)
    provenance_mode: str = "verified"

    def __post_init__(self):
        if self.provenance_mode not in {"verified", "source_snapshot"}:
            raise ValueError("Diana provenance mode must be verified or source_snapshot")
        forbidden = {
            "agent_name",
            "agent_version",
            "agent_config",
            "output_dir",
            "run_id",
            "redo_all",
        }
        if forbidden.intersection(self.configuration):
            raise ValueError(
                "Evaluation configuration may not override artifact or execution identity"
            )
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("Evaluation timeout must be positive and finite, or None")
        reject_inline_secrets(self.configuration)
        canonical_bytes(self.configuration)
        if "benchmark_name" not in self.configuration or "scorer_name" not in self.configuration:
            raise ValueError("Evaluation requires benchmark_name and scorer_name")
        samples = self.configuration.get("num_samples", 1)
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if self.configuration.get("benchmark_name") == "custom":
            tasks = self.configuration.get("benchmark_config", {}).get("problems", [])
            ids = [task.get("id") for task in tasks]
            if (
                not ids
                or len(ids) != len(set(ids))
                or any(not isinstance(value, str) or not _ID.fullmatch(value) for value in ids)
            ):
                raise ValueError("Custom evaluation requires nonempty, unique, safe task IDs")
        if any(not name.isidentifier() for name in self.credential_env.values()):
            raise ValueError("Credential references must name environment variables")
        if set(self.credential_env) - {"api_key", "token", "password", "authorization", "secret"}:
            raise ValueError(
                "credential_env may only inject credential fields, not artifact settings"
            )
        if any(not name.isidentifier() for name in self.scorer_credential_env.values()):
            raise ValueError("Scorer credential references must name environment variables")
        if set(self.scorer_credential_env) - {
            "api_key",
            "token",
            "password",
            "authorization",
            "secret",
        }:
            raise ValueError(
                "scorer_credential_env may only inject credential fields, not evaluator settings"
            )
        object.__setattr__(self, "imports", tuple(self.imports))
        object.__setattr__(self, "public_metadata_keys", tuple(self.public_metadata_keys))
        object.__setattr__(self, "configuration", freeze_mapping(self.configuration))
        object.__setattr__(self, "credential_env", freeze_mapping(self.credential_env))
        object.__setattr__(
            self,
            "scorer_credential_env",
            freeze_mapping(self.scorer_credential_env),
        )

    def public_identity(self) -> dict:
        # Digests identify protected data without persisting it in public history.
        return {
            "evaluation_digest": hashlib.sha256(
                canonical_bytes(dict(self.configuration))
            ).hexdigest(),
            "imports": list(self.imports),
            "public_metadata_keys": list(self.public_metadata_keys),
            "timeout_seconds": self.timeout_seconds,
            "credential_env_names": dict(self.credential_env),
            "scorer_credential_env_names": dict(self.scorer_credential_env),
            "provenance_mode": self.provenance_mode,
            "promotion_eligible": self.provenance_mode == "verified",
        }


_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")

_WORKER_ENV_KEYS = {
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "XDG_RUNTIME_DIR",
    "SYSTEMROOT",
    # Keep the caller's GPU confinement in model-capable harnesses unless an
    # explicit GPU was selected for this executor.
    "CUDA_VISIBLE_DEVICES",
    # Egress transport configuration: workers fetch pinned benchmark datasets
    # (HF Hub) and must traverse the same proxy as the caller. NO_PROXY keeps
    # loopback endpoints (the local serving adapter) direct.
    *_PROXY_ENV_KEYS,
    "NO_PROXY",
    "no_proxy",
    "HF_HOME",
    "HF_ENDPOINT",
    "HF_DATASETS_CACHE",
    "HF_HUB_CACHE",
    "CONTAINERS_REGISTRIES_CONF",
}

_IDENTITY_PROBE_TIMEOUT_S = 300.0

# Runs inside the configured interpreter: the worker validates its own
# runtime/implementation/plugin identities against exactly these values, so
# they must be collected in the environment that will actually execute.
_IDENTITY_PROBE = (
    "import json, sys\n"
    "from alphahebe.integrations.diana.runtime.provenance import (\n"
    "    implementation_identity,\n"
    "    plugin_identity,\n"
    "    verify_runtime,\n"
    ")\n"
    "print(json.dumps({\n"
    '    "runtime": verify_runtime(mode=sys.argv[1]),\n'
    '    "implementation": implementation_identity(),\n'
    '    "plugin_code": plugin_identity(tuple(sys.argv[2:])),\n'
    "}))\n"
)


class DianaExecutor:
    """Run each candidate in a fresh evaluator process with its own private outputs."""

    def __init__(
        self,
        output_root: str | Path,
        envelope: EvaluationEnvelope,
        *,
        python: str | Path | None = None,
        gpu: str | None = None,
        library_path: str | None = None,
    ):
        self.root = Path(output_root).resolve()
        self.envelope = envelope
        if python is not None:
            self.python = Path(python).absolute()
            if not self.python.is_file() or not os.access(self.python, os.X_OK):
                raise ValueError("evaluation python must be an installed executable")
        else:
            self.python = None
        if gpu is not None and (
            not re.fullmatch(r"[0-9]+(,[0-9]+)*", gpu)
            or len(set(gpu.split(","))) != len(gpu.split(","))
        ):
            raise ValueError("explicitly select unique physical GPU indices")
        if library_path is not None and not isinstance(library_path, str):
            raise ValueError("evaluation library path must be a string")
        self.gpu = gpu
        self.library_path = library_path
        # Created before the probe: the probe resolves imports from this
        # private root exactly as the worker will from its execution
        # directory, never from the caller's checkout. A preflight failure
        # removes the root directory this constructor just created (parents
        # created alongside it are left to the caller's output layout).
        fresh_root = not self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            if self.python is None:
                # The worker inherits this process's interpreter, so the
                # parent's own identities are the ones it will validate
                # against.
                self.runtime = verify_runtime(mode=envelope.provenance_mode)
                implementation = implementation_identity()
                plugin_code = plugin_identity(envelope.imports)
            else:
                self.runtime, implementation, plugin_code = self._probe_worker_identity()
        except BaseException:
            if fresh_root:
                self.root.rmdir()
            raise
        self.identity = {
            **envelope.public_identity(),
            "runtime": self.runtime,
            "implementation": implementation,
            "plugin_code": plugin_code,
            "launch": {
                "python": str(self.python) if self.python is not None else None,
                "gpu": self.gpu,
                "library_path": self.library_path,
            },
            "cost_coverage": {
                "wall_seconds": "measured",
                "tokens": "provider-reported; absent values use canonical zero defaults",
                "model_calls": "unavailable; canonical zero default is not measured zero",
                "tool_calls": "unavailable; canonical zero default is not measured zero",
            },
        }
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    def _launch_environment(self, *, for_execution: bool = False) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key in _WORKER_ENV_KEYS}
        if for_execution and self.envelope.configuration.get("benchmark_name") == "ale_bench":
            # Official judging must use the caller's selected engine and local
            # benchmark data, not silently fall back to another Docker socket or
            # download/cache location. These stay out of identity probes and
            # model requests; unrelated credentials remain excluded.
            for name in ("DOCKER_HOST", "ALE_BENCH_DATA", "ALE_BENCH_CACHE"):
                if name in os.environ:
                    env[name] = os.environ[name]
        if for_execution and self.envelope.configuration.get("benchmark_name") == "hle_verified":
            # The gated dataset loader reads HF_TOKEN from its process
            # environment. Never put its value in the durable worker request
            # or in the unrelated identity-probe subprocess.
            token = os.environ.get("HF_TOKEN")
            if token:
                env["HF_TOKEN"] = token
        if self.gpu is not None:
            # The trainer's GPU selection is authoritative for promotion
            # evaluation too; never let a different inherited confinement
            # silently move protected evaluation onto another device.
            env["CUDA_VISIBLE_DEVICES"] = self.gpu
        if self.library_path is not None:
            env["LD_LIBRARY_PATH"] = self.library_path
        if any(name in env for name in _PROXY_ENV_KEYS):
            # Forwarded proxies must never capture loopback traffic; workers
            # talk to colocated serving endpoints with bearer credentials.
            loopback = ("localhost", "127.0.0.1", "::1")
            for name, other in (("NO_PROXY", "no_proxy"), ("no_proxy", "NO_PROXY")):
                existing = env.get(name, env.get(other, ""))
                parts = [part for part in existing.split(",") if part]
                env[name] = ",".join(parts + [entry for entry in loopback if entry not in parts])
        return env

    def _probe_worker_identity(self) -> tuple[dict, dict, dict]:
        """Collect and vet the worker identities from the configured environment.

        The probe runs the exact interpreter, launch environment and
        import-resolution directory the worker will use, so the frozen
        identity can never describe different code than the one that
        executes. The child's report is then cross-checked against this
        package's own requirements: the child's ``verify_runtime`` reads the
        child's installed pin, so without this check a stale worker
        installation could authorize itself. Python and dependency versions
        are deliberately allowed to differ; the Diana pin and the Hebe
        implementation contract may not. Failing here is a preflight
        rejection: an environment that cannot run this exact worker could
        not execute protected evaluation either.
        """
        try:
            probe = subprocess.run(
                [
                    str(self.python),
                    "-c",
                    _IDENTITY_PROBE,
                    self.envelope.provenance_mode,
                    *self.envelope.imports,
                ],
                cwd=self.root,
                env=self._launch_environment(),
                capture_output=True,
                text=True,
                timeout=_IDENTITY_PROBE_TIMEOUT_S,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(
                f"Evaluation python {str(self.python)!r} could not be probed "
                f"({type(exc).__name__}; the probe budget is "
                f"{_IDENTITY_PROBE_TIMEOUT_S:.0f}s); the configured "
                "environment must be able to run the Diana worker"
            ) from exc
        if probe.returncode != 0:
            reason = (probe.stderr.strip().splitlines() or [""])[-1][:200]
            raise ValueError(
                f"Evaluation python {str(self.python)!r} failed to report the "
                f"worker identity: {reason or 'no diagnostics'}"
            )
        try:
            reported = json.loads(probe.stdout)
            runtime = reported["runtime"]
            implementation = reported["implementation"]
            plugin_code = reported["plugin_code"]
            if (
                not isinstance(runtime, dict)
                or not isinstance(runtime.get("commit"), str)
                or not isinstance(implementation, dict)
                or not isinstance(plugin_code, dict)
                or not all(isinstance(v, str) for v in plugin_code.values())
            ):
                raise ValueError("malformed identity report")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Evaluation python {str(self.python)!r} reported an unusable "
                f"worker identity: {type(exc).__name__}"
            ) from exc
        required_runtime = verify_runtime(mode=self.envelope.provenance_mode)
        if runtime["commit"] != required_runtime["commit"]:
            raise ValueError(
                f"Evaluation python {str(self.python)!r} pins AlphaDiana "
                f"{runtime['commit']!r}, but this Hebe installation requires "
                f"{required_runtime['commit']!r}; update the configured "
                "environment to the approved Diana package pin"
            )
        contract = ("package", "runtime", "mode", "anchor_digest", "core")
        if self.envelope.provenance_mode == "source_snapshot":
            contract += ("code_digest", "source")
        if any(runtime.get(name) != required_runtime[name] for name in contract):
            raise ValueError("Evaluation python runs a different Diana provenance contract")
        expected = implementation_identity()
        contract = ("package", "version", "code_digest", "core")
        if any(implementation.get(name) != expected[name] for name in contract):
            raise ValueError(
                f"Evaluation python {str(self.python)!r} runs a different Hebe "
                "implementation than the invoking package; install this exact "
                "Hebe build in the configured environment"
            )
        return runtime, implementation, plugin_code

    def execute(
        self, payload: ArtifactPayload, *, candidate_id: str, timeout_s: float | None = None
    ) -> ExecutionEvidence:
        deadline = Deadline(timeout_s)
        material = DianaAgentConfigCodec().load(payload)
        if material["name"] in {"pi", "deepseek_harness"} and {
            "candidate_root",
            "candidate_entry",
            "candidate_digest",
            "_execution_id",
        }.intersection(material["config"]):
            raise ValueError("Native plugin sources require the CAS-backed source executor")
        return self._execute_material(
            payload, material, candidate_id=candidate_id, **deadline.kwargs()
        )

    def _execute_material(
        self,
        payload: ArtifactPayload,
        material: dict,
        *,
        candidate_id: str,
        timeout_s: float | None = None,
    ) -> ExecutionEvidence:
        evidence, _ = self._run_material(
            payload, material, candidate_id=candidate_id, timeout_s=timeout_s
        )
        return evidence

    def _run_material(
        self,
        payload: ArtifactPayload,
        material: dict,
        *,
        candidate_id: str,
        timeout_s: float | None = None,
    ) -> tuple[ExecutionEvidence, dict | None]:
        """Private capture boundary; raw evaluator records never reach search methods.

        Training integrations may project explicitly authorized training samples
        here. Ordinary evaluation returns only the narrow ExecutionEvidence above.
        """
        Deadline(timeout_s)
        limits = [
            limit for limit in (self.envelope.timeout_seconds, timeout_s) if limit is not None
        ]
        deadline = Deadline(min(limits) if limits else None)
        started = time.monotonic()

        if not _EXECUTION_LABEL.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe label")
        require_bound_pi_ale_workspace(self.envelope.configuration, material)
        artifact_digest = hashlib.sha256(payload.content).hexdigest()
        if material["name"] in {"pi", "deepseek_harness"}:
            native_settings = material["config"]
        elif material["name"] == "hebe_prompt_harness" and material["config"]["target"] == "pi":
            native_settings = material["config"]["settings"]
        else:
            native_settings = None
        execution_id = uuid.uuid4().hex
        destination = self.root / execution_id
        request_path, result_path = destination / "request.json", destination / "result.json"
        request = {
            "agent": material,
            "evaluation": dict(self.envelope.configuration),
            "imports": list(self.envelope.imports),
            "public_metadata_keys": list(self.envelope.public_metadata_keys),
            "output_dir": str(destination / "traces"),
            "execution_id": execution_id,
            "implementation": self.identity["implementation"],
            "plugin_code": self.identity["plugin_code"],
            "runtime": self.runtime,
            "provenance_mode": self.envelope.provenance_mode,
        }
        # Only explicitly selected credential values enter the private worker request.
        for field_name, env_name in self.envelope.credential_env.items():
            value = os.environ.get(env_name)
            if not value:
                raise ValueError(
                    f"Required credential environment variable {env_name} is unavailable"
                )
            material["config"][field_name] = value
        scorer_credentials = {}
        for field_name, env_name in self.envelope.scorer_credential_env.items():
            value = os.environ.get(env_name)
            if not value:
                raise ValueError(
                    f"Required scorer credential environment variable {env_name} is unavailable"
                )
            scorer_credentials[field_name] = value
        request["scorer_credentials"] = scorer_credentials
        request_body = canonical_bytes(request)
        process_env = self._launch_environment(for_execution=True)
        interpreter = str(self.python) if self.python is not None else sys.executable
        destination.mkdir(mode=0o700)
        try:
            descriptor = os.open(request_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as output:
                output.write(request_body)
            if material["name"] in {"hebe_pi", "hebe_deepseek"}:
                from alphahebe.integrations.diana._internal.native_training import record_execution

                # Persist cleanup authority before launching the worker. A killed
                # worker must not be able to leave an unidentifiable Pi container.
                record_execution(destination, execution_id, settings=material["config"])
            with (destination / "worker.log").open("xb") as log:

                def record_worker(_pid):
                    (destination / "execution.json").write_text(
                        json.dumps(
                            {
                                "envelope_timeout_seconds": self.envelope.timeout_seconds,
                                "requested_timeout_seconds": timeout_s,
                                "worker_timeout_seconds": wait_timeout,
                            }
                        )
                    )

                try:
                    wait_timeout = deadline.kwargs().get("timeout_s")
                    completed = run_process_group(
                        [
                            interpreter,
                            "-m",
                            "alphahebe.integrations.diana.runtime.worker",
                            str(request_path),
                            str(result_path),
                        ],
                        cwd=destination,
                        stdout=log,
                        stderr=log,
                        env=process_env,
                        timeout=wait_timeout,
                        terminate_grace=0,
                        on_spawn=record_worker,
                    )
                    returncode = completed.returncode
                finally:
                    # Core settles the group before reaping. Detached source
                    # processes and native containers retain their distinct owners.
                    if self.envelope.configuration["scorer_name"] == "evox_native":
                        from alphadiana.harness.native_program import (
                            cleanup_native_processes,
                        )

                        # Seatbelt blocks new processes but macOS still
                        # permits setsid/setpgid. The private worker records
                        # PID+creation time before candidate import, so a
                        # detached candidate cannot escape outer cleanup.
                        try:
                            cleanup_native_processes(destination / "native-processes")
                        finally:
                            from alphahebe.integrations.pi.source_target import (
                                cleanup_source_processes,
                            )

                            cleanup_source_processes(destination / "source-processes")
                    if native_settings is not None:
                        from alphahebe.integrations.diana.runtime.native import native_harness

                        if native_settings.get("runtime") == "process":
                            native_harness().cleanup_process_execution(
                                execution_id, native_settings["process_root"]
                            )
                        else:
                            native_harness().cleanup_podman_execution(execution_id)
                    if material["name"] == "hebe_opencode":
                        from alphahebe.integrations.diana.models.opencode_worker import (
                            cleanup_worker,
                        )

                        cleanup_worker(destination)
                    if material["name"] in {"hebe_pi", "hebe_deepseek"}:
                        from alphahebe.integrations.diana._internal.native_training import (
                            cleanup_execution,
                        )

                        cleanup_execution(destination)
            if returncode != 0:
                raise RuntimeError("AlphaDiana worker failed; inspect its private execution log")
            result = json.loads(result_path.read_text())
            if result["runtime"] != self.runtime:
                raise RuntimeError("Worker runtime provenance mismatch")
            dataset_digest = result["dataset_digest"]
            if not isinstance(dataset_digest, str) or not re.fullmatch(
                "[0-9a-f]{64}", dataset_digest
            ):
                raise RuntimeError("Worker did not identify its resolved dataset")
            resolved_evaluator = hashlib.sha256(
                canonical_bytes(
                    {
                        "configuration": self.evaluator_digest,
                        "dataset": dataset_digest,
                    }
                )
            ).hexdigest()
            rows = result["records"]
            summary = result["summary"]
            if not rows or summary["failed"] or summary["completed"] != len(rows):
                raise RuntimeError("AlphaDiana produced incomplete evaluation evidence")
            plan = result["manifest"]
            expected = {
                (task_id, sample)
                for task_id in plan["expected_task_ids"]
                for sample in range(plan["num_samples"])
            }
            actual = [(row["task_id"], row.get("sample_index", 0)) for row in rows]
            if (
                len(expected) != plan["expected_sample_count"]
                or len(actual) != len(expected)
                or set(actual) != expected
            ):
                raise RuntimeError("AlphaDiana task/sample identity or cardinality mismatch")
            if self.envelope.configuration.get("ale_feedback") and rows[0]["score"] is None:
                from alphahebe.optimization.evidence.search import SearchNoSubmission

                raise SearchNoSubmission("No eligible public round")
            rewards = tuple(float(row["score"]) for row in rows)
            if not all(math.isfinite(reward) for reward in rewards):
                raise ValueError("AlphaDiana returned non-finite rewards")
            score = float(summary["mean_score"])
            if not math.isfinite(score):
                raise ValueError("AlphaDiana returned a non-finite score")
            tokens = summary["total_tokens"]
            evidence = ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=artifact_digest,
                execution_digest=hashlib.sha256(
                    canonical_bytes(
                        {
                            "artifact": artifact_digest,
                            "evaluator": resolved_evaluator,
                            "execution_id": execution_id,
                        }
                    )
                ).hexdigest(),
                evaluator_digest=resolved_evaluator,
                score=score,
                rewards=rewards,
                successes=tuple(bool(row["correct"]) for row in rows),
                trajectory_refs=(f"diana://{execution_id}", f"dataset://sha256/{dataset_digest}"),
                cost=ExecutionCost(
                    prompt_tokens=int(tokens.get("prompt_tokens", 0)),
                    completion_tokens=int(tokens.get("completion_tokens", 0)),
                    wall_seconds=time.monotonic() - started,
                ),
            )
            return evidence, result
        except Exception as exc:
            # Private provider error messages can contain task answers or secrets.
            evidence = ExecutionEvidence(
                candidate_id,
                "failed",
                artifact_digest=artifact_digest,
                evaluator_digest=self.evaluator_digest,
                error=(
                    f"AlphaDiana execution failed ({type(exc).__name__}); "
                    f"private run {execution_id}"
                ),
                cost=ExecutionCost(wall_seconds=time.monotonic() - started),
            )
            return evidence, None
        finally:
            # Credentials are needed only to launch the worker, never for replay storage.
            request_path.unlink(missing_ok=True)


class DianaEvidenceCollector:
    def __init__(self, repository: RunRepository, executor: DianaExecutor):
        self.repository = repository
        self.executor = executor

    def collect(
        self, version: ArtifactVersion, candidate_id: str, *, timeout_s: float | None = None
    ) -> ExecutionEvidence:
        deadline = Deadline(timeout_s)
        if self.repository.get_version(version.version_id) != version:
            raise ValueError("Artifact version identity mismatch")
        return self.executor.execute(
            self.repository.load_payload(version.version_id),
            candidate_id=candidate_id,
            **deadline.kwargs(),
        )
