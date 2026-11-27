"""Explicit Diana harness selection for checkpoint-bound sampling and evaluation.

Plugins implement the checkpoint-v1 contract: load and attest the supplied model,
honor hebe_sampling, isolate samples and capture every model call's native tokens.
Declaring the capability is an integration contract, not a security attestation
of arbitrary plugin code. Ordinary text-only traces do not satisfy it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace

from alphahebe._internal.immutable import freeze_mapping
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope


@dataclass(frozen=True, slots=True)
class ModelHarnessConfig:
    name: str
    version: str = "1"
    config: Mapping[str, object] = field(default_factory=dict)
    imports: tuple[str, ...] = ()

    def __post_init__(self):
        value = {"name": self.name, "version": self.version, "config": dict(self.config)}
        DianaAgentConfigCodec().validate(value)
        if set(self.config) & {
            "checkpoint",
            "hebe_sampling",
            "device",
            "hebe_checkpoint_contract",
            "_execution_id",
        }:
            raise ValueError(
                "checkpoint, device, sampling and execution identity are owned by the model job"
            )
        if not isinstance(self.imports, (tuple, list)) or any(
            not isinstance(module, str)
            or not module
            or any(not part.isidentifier() for part in module.split("."))
            for module in self.imports
        ):
            raise ValueError("harness imports must be module names")
        object.__setattr__(self, "config", freeze_mapping(self.config))
        object.__setattr__(self, "imports", tuple(sorted(set(self.imports))))

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical_bytes(asdict(self))).hexdigest()

    def envelope(self, envelope: EvaluationEnvelope) -> EvaluationEnvelope:
        imports = set(envelope.imports) | set(self.imports)
        if self.name == "hebe_local_model":
            imports.add("alphahebe.integrations.diana.models.harness")
        elif self.name == "hebe_opencode":
            imports.add("alphahebe.integrations.diana.models.opencode")
        elif self.name == "hebe_deepseek":
            imports.add("alphahebe.integrations.diana.models.deepseek")
        elif self.name == "hebe_pi":
            imports.add("alphahebe.integrations.diana.models.pi")
        return replace(envelope, imports=tuple(sorted(imports)))

    def bind(self, checkpoint: ModelCheckpoint, *, device: str) -> dict:
        if device not in {"cpu", "cuda"}:
            raise ValueError("checkpoint harness device must be cpu or confined cuda")
        return {
            "name": self.name,
            "version": self.version,
            "config": {
                **asdict(self)["config"],
                "checkpoint": asdict(checkpoint),
                "device": device,
                "hebe_checkpoint_contract": "v1",
            },
        }


def validate_checkpoint_harness(agent_class: type, material: dict) -> None:
    """Run in Diana's isolated worker, before harness setup or model loading."""
    if (
        material["config"].get("hebe_checkpoint_contract") != "v1"
        or getattr(agent_class, "hebe_checkpoint_contract", None) != "v1"
    ):
        raise ValueError(
            f"Diana harness {material['name']!r} lacks checkpoint-v1 training capture; "
            "configure a compatible adapter, no fallback harness is used"
        )
