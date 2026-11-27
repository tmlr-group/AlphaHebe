"""Bounded H/P rounds and training-only hard tasks in the existing run repository."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace

from alphahebe.artifacts.payload import ArtifactPayload
from alphahebe.optimization.lifecycle.contracts.sampling import TrainingBatch
from alphahebe.optimization.methods.model.self_hpo.optimizer import SelfHPOOptimizer, _names
from alphahebe.optimization.methods.model.self_hpo.runtime import read_training_batches
from alphahebe.runs import RepositoryError, RunRepository


@dataclass(frozen=True, slots=True)
class HardTaskHistory:
    attempted: tuple[str, ...] = ()
    succeeded: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("attempted", "succeeded", "unknown"):
            object.__setattr__(self, name, _names(getattr(self, name), name))
        if not set(self.succeeded) <= set(self.attempted):
            raise ValueError("successful tasks must have actual known training attempts")

    @property
    def hard_tasks(self):
        return tuple(sorted(set(self.attempted) - set(self.succeeded)))

    def observe(self, batches, training_task_ids):
        """Unknown outcomes alone never qualify a task for the hard set."""
        attempted, succeeded, unknown = map(set, (self.attempted, self.succeeded, self.unknown))
        allowed = set(training_task_ids)
        if not (attempted | succeeded | unknown) <= allowed:
            raise ValueError("hard-task history contains foreign training tasks")
        for batch in batches:
            if not isinstance(batch, TrainingBatch) or not set(batch.plan.task_ids) <= allowed:
                raise ValueError("hard-task observations must come from authorized training")
            batch.validate_for("grpo")
            for sample in batch.samples:
                if sample.success is None:
                    unknown.add(sample.task_id)
                else:
                    attempted.add(sample.task_id)
                    if sample.success:
                        succeeded.add(sample.task_id)
        return HardTaskHistory(
            *(tuple(sorted(values)) for values in (attempted, succeeded, unknown))
        )


def _payload(value, kind):
    return ArtifactPayload(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
        kind,
        "alphahebe",
        "application/json",
        "alphahebe.self-hpo-round.v1",
        "alphahebe.self-hpo-round",
        "1",
    )


class SelfHPORunner:
    """Fresh bounded runs only; retries never repeat reserved external work.

    The trainer factory returns an existing ModelTrainer. Its public v2 receipt
    authenticates observations; no extra backend method is required. Training
    versions here do not authorize protected promotion.
    """

    def __init__(self, repository: RunRepository):
        self.repository = repository

    def run(self, run_id, initial, *, rounds, proposer, sampler, trainer_factory):
        if not isinstance(initial, SelfHPOOptimizer):
            raise TypeError("Self-HPO requires its validated initial binding")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        identities = {
            name: json.loads(json.dumps(port.public_identity, sort_keys=True, allow_nan=False))
            for name, port in (("proposer", proposer), ("sampler", sampler))
        }
        self.repository.create_run(
            run_id,
            {
                "schema": "alphahebe.self-hpo-run.v1",
                "inputs": initial.prepare_inputs(),
                "rounds": rounds,
                "budget": {
                    "training_jobs": rounds,
                    "h_proposals": rounds,
                    "h_evaluations": 2 * rounds,
                },
                "ports": identities,
            },
        )
        history = HardTaskHistory()
        binding = initial
        state = self._commit(run_id, "initial", initial.prepare_inputs(), ())
        records = []
        for index in range(1, rounds + 1):
            for name, port in (("proposer", proposer), ("sampler", sampler)):
                if port.public_identity != identities[name]:
                    raise ValueError("Self-HPO phase port identity changed")
            binding = replace(
                binding,
                request=replace(
                    binding.request,
                    sampling=replace(binding.request.sampling, round_id=f"{run_id}-r{index}"),
                ),
            )
            selection, h_execution_id = self._execute(
                run_id,
                f"round-{index}-h",
                state,
                {
                    "phase": "h_step",
                    "policy": asdict(binding.request.checkpoint.policy),
                    **identities,
                },
                lambda _job_id, binding=binding: binding.h_step(proposer, sampler),
            )
            h_data = {
                "phase": "h_step",
                "execution_id": h_execution_id,
                "round": index,
                "policy": asdict(binding.request.checkpoint.policy),
                "proposal": asdict(selection.proposal),
                "parent_harness": asdict(selection.parent),
                "candidate_harness": asdict(selection.candidate),
                "selected_harness": asdict(selection.selected),
                "candidate_evaluation": "rejected"
                if selection.candidate_error is not None
                else "reused_identical_harness"
                if selection.candidate.digest == selection.parent.digest
                else "evaluated",
                "candidate_error": selection.candidate_error,
                "scores": list(selection.scores),
                "baseline_batch": selection.baseline.to_dict(),
                "candidate_batch": None
                if selection.proposed is None
                else selection.proposed.to_dict(),
            }
            state = self._commit(run_id, f"round-{index}-h", h_data, (state.version_id,))
            trainer = trainer_factory(selection.selected)

            def train(
                job_id, binding=binding, selection=selection, trainer=trainer, history=history
            ):
                result = binding.p_step(selection, trainer, job_id=job_id)
                batches = read_training_batches(
                    binding.request, result, trainer_identity=trainer.public_identity
                )
                observed = history.observe(batches, initial.request.sampling.task_ids)
                return result, observed

            (training, observed), p_execution_id = self._execute(
                run_id,
                f"round-{index}-p",
                state,
                {
                    "phase": "p_step",
                    "request_digest": binding.request.digest,
                    "trainer": trainer.public_identity,
                },
                train,
            )
            next_checkpoint = training.checkpoints[-1].checkpoint
            record = {
                "phase": "p_step",
                "execution_id": p_execution_id,
                "round": index,
                "parent_policy": asdict(binding.request.checkpoint.policy),
                "checkpoint": asdict(next_checkpoint),
                "harness": asdict(selection.selected),
                "harness_digest": selection.selected.digest,
                "h_scores": list(selection.scores),
                "training_request_digest": training.request_digest,
                "receipt_path": training.receipt_path,
                "receipt_sha256": training.receipt_sha256,
                "cost": asdict(training.cost),
                "history": asdict(observed),
                "next_search_task_ids": list(observed.hard_tasks),
            }
            state = self._commit(run_id, f"round-{index}-p", record, (state.version_id,))
            records.append({**record, "state_version_id": state.version_id})
            history = observed
            if not history.hard_tasks:
                break
            if index < rounds:
                binding = replace(
                    binding,
                    request=replace(
                        binding.request,
                        checkpoint=next_checkpoint,
                        sampling=replace(binding.request.sampling, policy=next_checkpoint.policy),
                    ),
                    harness=selection.selected,
                    search_task_ids=history.hard_tasks,
                )
        return {
            "schema": "alphahebe.self-hpo-result.v1",
            "status": "complete",
            "run_id": run_id,
            "completed_rounds": len(records),
            "stop_reason": "round_budget" if history.hard_tasks else "no_hard_tasks",
            "rounds": records,
            "final_state_version_id": state.version_id,
        }

    def _execute(self, run_id, key, state, envelope, operation):
        reservation = self.repository.reserve_execution(
            run_id=run_id,
            artifact_version_id=state.version_id,
            envelope=envelope,
            idempotency_key=key,
        )
        if not reservation.created:
            raise RepositoryError(
                "Self-HPO phase already reserved; inspect it instead of rerunning"
            )
        execution_id = reservation.execution.execution_id
        try:
            result = operation(execution_id)
        except BaseException as error:
            self.repository.finish_execution(
                execution_id,
                status="failed" if isinstance(error, Exception) else "cancelled",
                error=f"{type(error).__name__}: Self-HPO phase did not complete",
            )
            raise
        self.repository.finish_execution(execution_id, status="complete")
        return result, execution_id

    def _commit(self, run_id, key, value, parents):
        attempt = self.repository.record_attempt(
            run_id=run_id,
            method_id="self_hpo",
            status="materialized",
            parent_version_ids=parents,
            idempotency_key=key,
        )
        return self.repository.commit_artifact(
            run_id=run_id,
            attempt_id=attempt.attempt_id,
            payload=_payload(value, "self_hpo_round"),
            parent_version_ids=parents,
            mutation={"phase": key},
            idempotency_key=key,
        )
