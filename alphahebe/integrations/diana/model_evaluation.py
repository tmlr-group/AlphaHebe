"""Bind a committed model version to independent Diana evaluation and linked replay."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, replace
from pathlib import Path

from alphahebe.artifacts import ArtifactVersion
from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
from alphahebe.evidence import ExecutionEvidence
from alphahebe.integrations.diana.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.runs import RepositoryError, RunRepository
from alphahebe.runs.records import ReproductionReport, ReproductionStatus
from alphahebe.search.model.sampling import SamplingPlan


class DianaModelEvaluator:
    """Evaluator owns held-out inputs; the trainer receives only its public identity."""

    def __init__(
        self,
        repository: RunRepository,
        output_root: str | Path,
        envelope: EvaluationEnvelope,
        *,
        task_ids: tuple[str, ...],
        max_new_tokens: int,
        temperature: float = 1.0,
        seed: int = 0,
        device: str = "cpu",
        harness: ModelHarnessConfig | dict | None = None,
        python: str | Path | None = None,
        gpu: str | None = None,
        library_path: str | None = None,
    ):
        if envelope.provenance_mode != "verified":
            raise ValueError("Model evaluation requires verified provenance")
        self.repository = repository
        self.output_root = Path(output_root)
        self.task_ids = tuple(task_ids)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.seed = seed
        self.device = device
        self.python = python
        self.gpu = gpu
        self.library_path = library_path
        self.harness = (
            ModelHarnessConfig(**harness)
            if isinstance(harness, dict)
            else harness
            if harness is not None
            else ModelHarnessConfig("hebe_local_model")
        )
        if not isinstance(self.harness, ModelHarnessConfig):
            raise TypeError("harness must be a ModelHarnessConfig")
        # Validate public sampling settings without needing any model or GPU.
        SamplingPlan(
            "model-evaluation",
            PolicyIdentity("0" * 64, "0" * 64, "0" * 64),
            self.task_ids,
            1,
            max_new_tokens,
            temperature,
            seed,
        )
        if device not in {"cpu", "cuda"}:
            raise ValueError("model evaluation device must be cpu or explicitly confined cuda")
        if envelope.credential_env:
            raise ValueError("local checkpoint evaluation does not accept credential injection")
        self.envelope = replace(
            self.harness.envelope(envelope),
            public_metadata_keys=tuple(
                sorted(set(envelope.public_metadata_keys) | {"sample_index"})
            ),
        )
        self.executor = DianaExecutor(
            self.output_root,
            self.envelope,
            python=python,
            gpu=gpu,
            library_path=library_path,
        )

    @property
    def public_identity(self) -> dict:
        return {
            "schema": "alphahebe.model-evaluation.v2",
            "harness_digest": self.harness.digest,
            "evaluator": self.executor.identity,
            "task_set_digest": hashlib.sha256(canonical_bytes(sorted(self.task_ids))).hexdigest(),
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "seed": self.seed,
            "device": self.device,
            "model_runtime": {
                "python": str(Path(self.python)) if self.python is not None else None,
                "gpu": self.gpu,
                "library_path": self.library_path,
            },
        }

    def collect(self, version: ArtifactVersion, candidate_id: str) -> ExecutionEvidence:
        return self._evaluate(version, candidate_id)[0]

    def _evaluate(self, version: ArtifactVersion, candidate_id: str):
        if self.repository.get_version(version.version_id) != version:
            raise ValueError("model version identity differs from the repository")
        payload = self.repository.load_payload(version.version_id)
        if hashlib.sha256(payload.content).hexdigest() != version.artifact_digest:
            raise ValueError("committed model artifact digest mismatch")
        checkpoint = ModelCheckpoint.from_payload(payload)
        checkpoint.verify()
        plan = SamplingPlan(
            "model-evaluation",
            checkpoint.policy,
            self.task_ids,
            self.envelope.configuration.get("num_samples", 1),
            self.max_new_tokens,
            self.temperature,
            self.seed,
        )
        codec = DianaAgentConfigCodec()
        material = self.harness.bind(checkpoint, device=self.device)
        material["config"]["hebe_sampling"] = asdict(plan)
        agent_payload = codec.dump(material)
        evidence, result = self.executor._run_material(
            agent_payload, material, candidate_id=candidate_id
        )
        checkpoint.verify()
        if evidence.status == "complete" and (
            result is None or set(result["manifest"]["expected_task_ids"]) != set(self.task_ids)
        ):
            raise ValueError("Diana evaluated a different protected task set")
        if evidence.status == "complete":
            for row in result["records"]:
                capture = row.get("metadata", {}).get("hebe_training", {})
                if (
                    capture.get("tokens_native") is not True
                    or canonical_bytes(capture.get("policy"))
                    != canonical_bytes(asdict(checkpoint.policy))
                    or canonical_bytes(capture.get("sampling_plan"))
                    != canonical_bytes(asdict(plan))
                ):
                    raise ValueError(
                        "Diana model evidence does not attest the requested checkpoint/plan"
                    )
        # Model manifests and executable harness material are distinct artifacts.
        # Explicitly bind both identities; never pretend the native execution
        # originally ran the model manifest as an agent configuration.
        return replace(
            evidence,
            artifact_digest=version.artifact_digest,
            execution_digest=hashlib.sha256(
                canonical_bytes(
                    {
                        "model_artifact": version.artifact_digest,
                        "agent_material": evidence.artifact_digest,
                        "native_execution": evidence.execution_digest,
                    }
                )
            ).hexdigest(),
            evaluator_digest=hashlib.sha256(
                canonical_bytes(
                    {
                        "native_evaluator": evidence.evaluator_digest,
                        "model_evaluation": self.public_identity,
                    }
                )
            ).hexdigest(),
        ), result

    def replay(self, execution_id: str, *, idempotency_key: str) -> ExecutionEvidence:
        original = self.repository.get_execution(execution_id)
        binding = dict(original.envelope)
        candidate_id = binding.pop("candidate_id", None)
        if binding.pop("authority", None) != "promotion" or canonical_bytes(
            binding
        ) != canonical_bytes(self.public_identity):
            raise ValueError("replay requires the exact original protected model evaluator")
        reservation = self.repository.reserve_execution(
            run_id=original.run_id,
            artifact_version_id=original.artifact_version_id,
            envelope=original.envelope,
            replay_of_execution_id=original.execution_id,
            idempotency_key=idempotency_key,
        )
        if not reservation.created:
            raise RepositoryError("replay already exists; inspect it rather than executing twice")
        replay_id = reservation.execution.execution_id
        try:
            evidence = self.collect(
                self.repository.get_version(original.artifact_version_id), candidate_id
            )
        except BaseException as exc:
            self.repository.finish_execution(
                replay_id,
                status="failed" if isinstance(exc, Exception) else "cancelled",
                error=f"{type(exc).__name__}: model replay did not complete",
            )
            raise
        self.repository.finish_execution(
            replay_id,
            status=evidence.status,
            protected_evidence_ref="protected-evidence://sha256/"
            + hashlib.sha256(canonical_bytes(asdict(evidence))).hexdigest(),
            trajectory_refs=evidence.trajectory_refs,
            cost=asdict(evidence.cost),
            error=evidence.error,
            reproduction=ReproductionReport(
                execution_rerun=ReproductionStatus(
                    "available" if evidence.status == "complete" else "blocked"
                ),
                runtime_resume=ReproductionStatus("not_requested"),
                numeric_equivalence=ReproductionStatus(
                    "unknown", "A real rerun is not by itself proof of identical numeric outputs."
                ),
            ),
        )
        return evidence


class DianaModelSearchEvaluator(DianaModelEvaluator):
    """Explicit training-only projection; never wrap a protected task envelope.

    The caller authorizes ``project(records)`` and its immutable identity. It
    returns only ``examples`` and ``evidence_ids`` for the fixed ordered tasks.
    Raw native records stay in the evaluator; the optimizer reads this projection.
    """

    def __init__(
        self, repository, output_root, envelope, *, project, projection_identity, **settings
    ):
        if (
            not callable(project)
            or not isinstance(projection_identity, dict)
            or not projection_identity
        ):
            raise ValueError("Model search needs an authorized projection and identity")
        canonical_bytes(projection_identity)
        self.project = project
        self.projection_identity = copy.deepcopy(projection_identity)
        self._observations = {}
        super().__init__(repository, output_root, envelope, **settings)

    @property
    def public_identity(self):
        return {
            **super().public_identity,
            "authority": "search",
            "projection": copy.deepcopy(self.projection_identity),
        }

    def collect(self, version, candidate_id):
        evidence, result = self._evaluate(version, candidate_id)
        if evidence.status == "complete":
            projected = self.project(copy.deepcopy(result["records"]))
            self._observations[candidate_id] = (evidence, copy.deepcopy(projected))
        return evidence

    def feedback(self, evidence):
        saved, projected = self._observations[evidence.candidate_id]
        if saved != evidence:
            raise ValueError("Model search projection differs from its measured evidence")
        return copy.deepcopy(projected)


if __name__ == "__main__":
    import argparse
    import json
    import signal

    def cancel(signum, frame):
        raise KeyboardInterrupt("model evaluation replay cancellation requested")

    signal.signal(signal.SIGTERM, cancel)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument(
        "evaluation_spec", type=Path, help="Private envelope plus fixed sampling settings"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("execution_id")
    parser.add_argument("idempotency_key")
    args = parser.parse_args()
    spec = json.loads(args.evaluation_spec.read_text())
    envelope = EvaluationEnvelope(**spec.pop("envelope"))
    evaluator = DianaModelEvaluator(RunRepository(args.repository), args.output, envelope, **spec)
    print(
        json.dumps(
            asdict(evaluator.replay(args.execution_id, idempotency_key=args.idempotency_key)),
            allow_nan=False,
        )
    )
