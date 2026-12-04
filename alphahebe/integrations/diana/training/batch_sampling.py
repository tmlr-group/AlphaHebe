"""Diana group sampling projected into a token-native training contract.

Only training-capable harnesses may emit ``metadata.hebe_training``. Ordinary
evaluation transcripts, quantized logprob sidecars and re-tokenized answers are
not training records. Actual model/tokenizer attestation is owned by the harness
adapter; matching a requested display name is not sufficient.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from alphahebe.artifacts import ArtifactPayload
from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.diana.training.capture import native_capture_type
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)


def project_training_batch(plan: SamplingPlan, result: dict, *, algorithm: str) -> TrainingBatch:
    """Extract only native generated tokens and training scores, never private gold."""
    manifest = result["manifest"]
    if manifest.get("samples_independent") is not True:
        raise ValueError("Training sampling requires independent harness samples")
    if manifest.get("num_samples") != plan.group_size:
        raise ValueError("Diana sampling cardinality differs from the requested group size")
    if set(manifest["expected_task_ids"]) != set(plan.task_ids):
        raise ValueError("Diana sampled tasks differ from the sampling plan")
    samples = []
    for row in result["records"]:
        if (
            row.get("score_status") != "valid_scored"
            or row.get("error")
            or row.get("finish_reason") in {"timeout", "preserved_failure"}
        ):
            raise ValueError("training requires completed, validly scored trajectories")
        capture = row.get("metadata", {}).get("hebe_training")
        if not isinstance(capture, dict) or capture.get("tokens_native") is not True:
            raise ValueError("Harness does not provide native training-token capture")
        if capture.get("trajectory_complete") is not True:
            raise ValueError("training does not accept partial trajectory capture")
        if canonical_bytes(capture.get("sampling_plan")) != canonical_bytes(asdict(plan)):
            raise ValueError("Harness sampling settings differ from the requested plan")
        schema = capture.get("schema")
        if isinstance(schema, str) and schema.startswith("alphadiana.native-training."):
            native = native_capture_type().from_dict(capture)
            if native.task_id != row["task_id"] or native.sample_index != row["sample_index"]:
                raise ValueError("Native capture task/sample differs from its scored row")
        samples.append(
            TrainingSample(
                round_id=capture["round_id"],
                task_id=row["task_id"],
                sample_index=row["sample_index"],
                policy=PolicyIdentity(**capture["policy"]),
                turns=tuple(TokenTurn(**turn) for turn in capture["turns"]),
                reward=row["score"],
                success=row.get("correct"),
            )
        )
    batch = TrainingBatch(plan, tuple(samples))
    batch.validate_for(algorithm)
    return batch


class DianaTrainingSampler:
    """Execute an explicitly training-owned envelope using Hebe's sampling plan.

    A final-promotion envelope must never be supplied here. No evaluation history
    is automatically harvested; each call launches a fresh, bounded Diana run.
    """

    def __init__(self, output_root: str | Path, training_envelope: EvaluationEnvelope):
        self.output_root = Path(output_root)
        self.training_envelope = training_envelope

    def sample(
        self, payload: ArtifactPayload, plan: SamplingPlan, *, algorithm: str
    ) -> TrainingBatch:
        if algorithm not in {"sft", "grpo"}:
            raise ValueError("supported training algorithms are sft and grpo")
        if algorithm == "grpo" and plan.group_size < 2:
            raise ValueError("GRPO requires at least two samples per task")
        codec = DianaAgentConfigCodec()
        material = codec.load(payload)
        if material["name"] == "hebe_opencode" and algorithm != "sft":
            raise ValueError("OpenCode checkpoint capture is SFT-only, not a GRPO rollout backend")
        if "hebe_sampling" in material["config"]:
            raise ValueError("hebe_sampling is owned by the sampling plan, not agent material")
        material["config"]["hebe_sampling"] = asdict(plan)
        sampled_payload = codec.dump(material)
        envelope = replace(
            self.training_envelope,
            public_metadata_keys=tuple(
                sorted(set(self.training_envelope.public_metadata_keys) | {"sample_index"})
            ),
            configuration={
                **self.training_envelope.configuration,
                "num_samples": plan.group_size,
            },
        )
        executor = DianaExecutor(self.output_root, envelope)
        evidence, result = executor._run_material(
            sampled_payload, material, candidate_id=plan.round_id
        )
        if evidence.status != "complete" or result is None:
            raise RuntimeError("Diana training sampling failed; inspect its private execution log")
        return project_training_batch(plan, result, algorithm=algorithm)
