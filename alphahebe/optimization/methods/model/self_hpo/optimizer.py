"""Bind and execute Self-HPO phases through explicit sampling/training ports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace

from alphahebe._internal.immutable import freeze_mapping
from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.optimization.lifecycle.contracts.sampling import TrainingBatch
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelTrainingRequest,
    ModelTrainingResult,
)


class HarnessEvaluationError(RuntimeError):
    """A trusted sampler rejected terminal candidate evidence after cleanup.

    Uncertain executions, cleanup failures and identity drift must propagate
    separately; this exception never authorizes replay of an external attempt.
    """


@dataclass(frozen=True, slots=True)
class HarnessProposal:
    """A trusted proposer binds its recorded call to this policy and parent."""

    policy: PolicyIdentity
    parent_harness_digest: str
    changes: Mapping[str, object]
    evidence_ref: str

    def __post_init__(self):
        if not isinstance(self.policy, PolicyIdentity):
            raise TypeError("proposal requires a policy identity")
        if not isinstance(self.changes, Mapping) or not self.changes:
            raise ValueError("proposal requires nonempty configuration changes")
        if not isinstance(self.evidence_ref, str) or not self.evidence_ref.strip():
            raise ValueError("proposal requires retained proposer evidence")
        object.__setattr__(self, "changes", freeze_mapping(self.changes))


@dataclass(frozen=True, slots=True)
class HarnessSearchResult:
    parent: ModelHarnessConfig
    candidate: ModelHarnessConfig
    proposal: HarnessProposal
    baseline: TrainingBatch
    proposed: TrainingBatch | None
    candidate_error: str | None = None

    def __post_init__(self):
        self.baseline.validate_for("grpo")
        if self.proposed is None:
            if not isinstance(self.candidate_error, str) or not self.candidate_error.strip():
                raise ValueError("rejected candidate requires retained failure evidence")
        else:
            if self.candidate_error is not None:
                raise ValueError("evaluated candidate cannot also have a failure")
            self.proposed.validate_for("grpo")
            if self.baseline.plan != self.proposed.plan:
                raise ValueError("H-step evaluations must use the same policy/tasks/sampling plan")
        if (
            self.proposal.policy != self.baseline.plan.policy
            or self.proposal.parent_harness_digest != self.parent.digest
            or (self.parent.name, self.parent.version, self.parent.imports)
            != (self.candidate.name, self.candidate.version, self.candidate.imports)
        ):
            raise ValueError("H-step proposal/candidate has a foreign identity")
        expected = asdict(self.parent)["config"]
        expected.update(asdict(self.proposal)["changes"])
        if expected != self.candidate.config:
            raise ValueError("H-step candidate differs from its declared proposal")

    @property
    def scores(self):
        return tuple(
            None
            if batch is None
            else sum(sample.reward for sample in batch.samples) / len(batch.samples)
            for batch in (self.baseline, self.proposed)
        )

    @property
    def selected(self):
        before, after = self.scores
        return self.candidate if after is not None and after > before else self.parent


def _names(values, label, *, required=False):
    if not isinstance(values, (tuple, list)) or (required and not values):
        raise ValueError(f"{label} requires a {'nonempty ' if required else ''}sequence")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{label} must contain nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must not contain duplicates")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class SelfHPOOptimizer:
    """Phase execution is explicit; resolving the method launches no resources."""

    request: ModelTrainingRequest
    harness: ModelHarnessConfig
    search_task_ids: tuple[str, ...]
    mutable_fields: tuple[str, ...]
    validation_task_ids: tuple[str, ...] = ()
    test_task_ids: tuple[str, ...] = ()

    method_id = "self_hpo"

    def __post_init__(self):
        if not isinstance(self.request, ModelTrainingRequest):
            raise TypeError("request must be a ModelTrainingRequest")
        if self.request.algorithm != "grpo":
            raise ValueError("initial Self-HPO binding requires GRPO")
        if not isinstance(self.harness, ModelHarnessConfig):
            raise TypeError("harness must be a ModelHarnessConfig")
        for name in (
            "search_task_ids",
            "mutable_fields",
            "validation_task_ids",
            "test_task_ids",
        ):
            object.__setattr__(
                self,
                name,
                _names(
                    getattr(self, name),
                    name,
                    required=name in {"search_task_ids", "mutable_fields"},
                ),
            )
        training = set(self.request.sampling.task_ids)
        search = set(self.search_task_ids)
        validation = set(self.validation_task_ids)
        testing = set(self.test_task_ids)
        if not search <= training:
            raise ValueError("initial H-step search tasks must be a subset of training tasks")
        if (training | search) & (validation | testing) or validation & testing:
            raise ValueError(
                "validation/test tasks must be disjoint from training/search and each other"
            )
        if set(self.mutable_fields) - set(self.harness.config):
            raise ValueError("mutable_fields must reference existing harness configuration fields")
        self.request.checkpoint.verify()

    def prepare_inputs(self) -> dict:
        """Return detached identities, not proof of runtime harness compatibility."""
        self.request.checkpoint.verify()
        return {
            "schema": "alphahebe.self-hpo-inputs.v1",
            "method": self.method_id,
            "status": "bound",
            "policy": asdict(self.request.checkpoint.policy),
            "harness": asdict(self.harness),
            "harness_digest": self.harness.digest,
            "request": asdict(self.request),
            "request_digest": self.request.digest,
            "search_task_ids": list(self.search_task_ids),
            "validation_task_ids": list(self.validation_task_ids),
            "test_task_ids": list(self.test_task_ids),
            "mutable_fields": list(self.mutable_fields),
        }

    def verify_sampling(self, batch: TrainingBatch, *, harness_digest: str) -> dict:
        """Verify a trusted Diana sampler's batch; never attest arbitrary text traces."""
        self.request.checkpoint.verify()
        if not isinstance(batch, TrainingBatch):
            raise TypeError("sampling must return a native TrainingBatch")
        if harness_digest != self.harness.digest:
            raise ValueError("sampling harness differs from the bound harness")
        if batch.plan != self.request.sampling:
            raise ValueError("sampling plan differs from the bound policy/tasks/settings")
        batch.validate_for("grpo")
        return {
            "status": "sampling_verified",
            "samples": len(batch.samples),
            "turns": sum(len(sample.turns) for sample in batch.samples),
            "response_tokens": sum(
                len(turn.response_token_ids) for sample in batch.samples for turn in sample.turns
            ),
            "policy": asdict(batch.plan.policy),
            "harness_digest": harness_digest,
        }

    def h_step(self, proposer, sampler) -> HarnessSearchResult:
        """Self-propose once, then compare on the same training-search plan.

        proposer.propose(checkpoint, parent_digest, fields, feedback) returns a
        HarnessProposal. sampler.sample(checkpoint, harness, plan) returns native
        TrainingBatch evidence. These are trusted integration ports, not claims
        that arbitrary callback output attests a model execution.
        """
        self.request.checkpoint.verify()
        plan = replace(self.request.sampling, task_ids=self.search_task_ids)
        identities = [
            json.dumps(port.public_identity, sort_keys=True, allow_nan=False)
            for port in (proposer, sampler)
        ]

        def verify_ports():
            if identities != [
                json.dumps(port.public_identity, sort_keys=True, allow_nan=False)
                for port in (proposer, sampler)
            ]:
                raise ValueError("H-step port identity changed during execution")

        def sample(harness):
            batch = sampler.sample(self.request.checkpoint, harness, plan)
            verify_ports()
            if not isinstance(batch, TrainingBatch) or batch.plan != plan:
                raise ValueError("H-step sampler returned a foreign sampling plan")
            batch.validate_for("grpo")
            return batch

        baseline = sample(self.harness)
        fields = {name: asdict(self.harness)["config"][name] for name in self.mutable_fields}
        feedback = {
            task: sum(s.reward for s in baseline.samples if s.task_id == task) / plan.group_size
            for task in plan.task_ids
        }
        proposal = proposer.propose(self.request.checkpoint, self.harness.digest, fields, feedback)
        verify_ports()
        if not isinstance(proposal, HarnessProposal):
            raise TypeError("H-step proposer must return a HarnessProposal")
        if (
            proposal.policy != self.request.checkpoint.policy
            or proposal.parent_harness_digest != self.harness.digest
        ):
            raise ValueError("proposal belongs to a foreign policy or harness")
        if set(proposal.changes) - set(self.mutable_fields):
            raise ValueError("proposal changes fields outside the declared allowlist")
        config = asdict(self.harness)["config"]
        config.update(asdict(proposal)["changes"])
        candidate = replace(self.harness, config=config)
        # An unchanged artifact is the same candidate; another stochastic draw
        # cannot establish an improvement and needlessly repeats external work.
        candidate_error = None
        try:
            proposed = baseline if candidate.digest == self.harness.digest else sample(candidate)
        except HarnessEvaluationError as error:
            verify_ports()
            proposed, candidate_error = None, str(error)
        self.request.checkpoint.verify()
        return HarnessSearchResult(
            self.harness, candidate, proposal, baseline, proposed, candidate_error
        )

    def p_step(
        self, selection: HarnessSearchResult, trainer, *, job_id: str
    ) -> ModelTrainingResult:
        """Train under the selected harness and authenticate the resulting receipt."""
        if (
            not isinstance(selection, HarnessSearchResult)
            or selection.parent != self.harness
            or selection.baseline.plan
            != replace(self.request.sampling, task_ids=self.search_task_ids)
        ):
            raise ValueError("P-step selection differs from this round's H-step binding")
        if set(selection.proposal.changes) - set(self.mutable_fields):
            raise ValueError("P-step proposal exceeds this round's allowlist")
        identity = json.dumps(trainer.public_identity, sort_keys=True, allow_nan=False)
        if json.loads(identity).get("harness_digest") != selection.selected.digest:
            raise ValueError("P-step trainer must bind the selected harness")
        self.request.checkpoint.verify()
        result = trainer.train(self.request, job_id=job_id)
        if json.dumps(trainer.public_identity, sort_keys=True, allow_nan=False) != identity:
            raise ValueError("P-step trainer changed during dispatch")
        if not isinstance(result, ModelTrainingResult):
            raise TypeError("P-step requires an attested ModelTrainingResult")
        result.verify(self.request)
        for item in result.checkpoints:
            policy = item.checkpoint.policy
            if (
                policy.tokenizer_digest != self.request.checkpoint.policy.tokenizer_digest
                or policy.chat_template_digest
                != self.request.checkpoint.policy.chat_template_digest
            ):
                raise ValueError("P-step changed the tokenizer or chat template")
        self.request.checkpoint.verify()
        return result
