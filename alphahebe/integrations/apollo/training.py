"""Project already completed Apollo trajectories onto Hebe's training contract.

Apollo owns execution and native capture. The caller supplies training scores and
attests the loaded policy's provenance; this adapter neither runs nor scores tasks.
It never re-tokenizes visible text or synthesizes missing behavior probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from alphacore.generation.base import GenerationRequest, GenerationResponse, Provenance

from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)

if TYPE_CHECKING:
    from alphaapollo.native_runtime import AgentResult


def project_training_batch(
    plan: SamplingPlan,
    results: Mapping[tuple[str, int], AgentResult],
    *,
    scores: Mapping[tuple[str, int], tuple[float, bool | None]],
    expected_provenance: Provenance,
    algorithm: str,
) -> TrainingBatch:
    """Receive explicitly selected, scored ``native_runtime.AgentResult`` objects.

    Keys are ``(task_id, sample_index)``; completion order is never an identity.
    Each score is ``(reward, success)`` from the caller's training scorer. Possession
    of a trajectory does not grant training permission: callers select authorized
    records and bind provenance to their actual loaded checkpoint. The three
    provenance fingerprints must use the plan's content digests, rather than
    mutable model names or a rollout-step counter. Matching declarations alone
    cannot prove that a remote producer used those weights.

    This adapter supports environment-terminal, untruncated native trajectories.
    Text-only exports and runtime-interrupted episodes are not accepted. SFT may
    omit log probabilities; on-policy algorithms retain TrainingBatch's guards.
    """
    if not isinstance(plan, SamplingPlan):
        raise TypeError("plan must be a SamplingPlan")
    if not isinstance(expected_provenance, Provenance):
        raise TypeError("expected_provenance must be a Core Provenance")
    if (
        expected_provenance.weights_version,
        expected_provenance.tokenizer_fingerprint,
        expected_provenance.chat_template_fingerprint,
    ) != (
        plan.policy.weights_digest,
        plan.policy.tokenizer_digest,
        plan.policy.chat_template_digest,
    ) or not expected_provenance.actor.strip():
        raise ValueError("Apollo provenance must bind the sampling plan's content identities")
    expected = {
        (task_id, sample_index)
        for task_id in plan.task_ids
        for sample_index in range(plan.group_size)
    }
    for name, values in (("results", results), ("scores", scores)):
        if (
            not isinstance(values, Mapping)
            or any(
                not isinstance(key, tuple)
                or len(key) != 2
                or not isinstance(key[0], str)
                or type(key[1]) is not int
                for key in values
            )
            or set(values) != expected
        ):
            raise ValueError(f"Apollo {name} must contain exactly the requested task/sample groups")

    # Only explicit Apollo projection loads the optional provider, via its public port.
    from alphaapollo import native_runtime

    version = getattr(native_runtime, "NATIVE_RUNTIME_API_VERSION", None)
    if type(version) is not int or version != 1:
        raise RuntimeError("AlphaHebe requires Apollo native-runtime API version 1")

    samples = []
    request_ids: set[str] = set()
    for task_id in plan.task_ids:
        for sample_index in range(plan.group_size):
            result = results[(task_id, sample_index)]
            if not isinstance(result, native_runtime.AgentResult):
                raise TypeError("Apollo projection requires public AgentResult records")
            if result.task_id != task_id:
                raise ValueError("Apollo result task differs from its selected task identity")
            if (
                not result.turns
                or result.output_truncated
                or not result.turns[-1].environment_transition.done
            ):
                raise ValueError(
                    "Apollo training requires complete, untruncated terminal trajectories"
                )
            if result.final_text != getattr(result.turns[-1].generation_response, "content", None):
                raise ValueError("Apollo final text differs from its captured final response")
            turns = []
            for turn in result.turns:
                request, response = turn.generation_request, turn.generation_response
                if not isinstance(request, GenerationRequest) or not isinstance(
                    response, GenerationResponse
                ):
                    raise TypeError("Apollo turns require Core generation request/response records")
                if (
                    request.sample_id != sample_index
                    or type(response.sample_id) is not int
                    or response.sample_id != sample_index
                    or response.group_id != request.group_id
                    or response.request_id != request.request_id
                    or request.request_id in request_ids
                ):
                    raise ValueError("Apollo generation identity is mismatched or reused")
                request_ids.add(request.request_id)
                if (
                    request.model != expected_provenance.policy_model
                    or response.provenance != expected_provenance
                ):
                    raise ValueError("Apollo generation provenance differs from the bound policy")
                if (
                    request.sampling.temperature != plan.temperature
                    or request.sampling.max_tokens != plan.max_new_tokens
                ):
                    raise ValueError("Apollo generation sampling settings differ from the plan")
                if (
                    response.prompt_token_ids is None
                    or response.response_token_ids is None
                    or response.finish_reason not in {"stop", "tool_calls"}
                ):
                    raise ValueError("Apollo turn lacks complete native token capture")
                turns.append(
                    TokenTurn(
                        response.prompt_token_ids,
                        response.response_token_ids,
                        (1,) * len(response.response_token_ids),
                        response.response_logprobs,
                    )
                )
            reward, success = scores[(task_id, sample_index)]
            samples.append(
                TrainingSample(
                    plan.round_id, task_id, sample_index, plan.policy, tuple(turns), reward, success
                )
            )
    batch = TrainingBatch(plan, tuple(samples))
    batch.validate_for(algorithm)
    return batch
