"""Diana sampling adapter for the Self-HPO harness-search port."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope


@dataclass(frozen=True, slots=True)
class DianaHarnessSampler:
    """Bind Self-HPO's sampling port to DianaTrainingSampler's public method.

    A rejected/uncertain execution propagates unchanged. This adapter has no
    authority to relax native capture admission or retry an external attempt.
    """

    output_root: str | Path
    training_envelope: EvaluationEnvelope
    device: str = "cuda"

    def __post_init__(self):
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("sampling device must be cpu or confined cuda")

    @property
    def public_identity(self):
        return {
            "interface": "self-hpo.diana-checkpoint-sampling.v1",
            "training": self.training_envelope.public_identity(),
            "device": self.device,
        }

    def sample(self, checkpoint, harness, plan):
        from alphahebe.integrations.diana.training.batch_sampling import DianaTrainingSampler

        if checkpoint.policy != plan.policy:
            raise ValueError("sampling checkpoint differs from the requested policy")
        payload = DianaAgentConfigCodec().dump(harness.bind(checkpoint, device=self.device))
        sampler = DianaTrainingSampler(self.output_root, harness.envelope(self.training_envelope))
        return sampler.sample(payload, plan, algorithm="grpo")
