"""Constructed public Apollo records exercise the receiving boundary, without a model."""

from __future__ import annotations

from dataclasses import replace

import pytest
from alphacore.environments.lifecycle import EnvironmentTransition
from alphacore.generation.base import (
    GenerationRequest,
    GenerationResponse,
    Provenance,
    SamplingOptions,
)

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.backends.verl.rollouts.rollout_tensors import build_rollout_row
from alphahebe.integrations.apollo.training import project_training_batch
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TrainingBatch

runtime = pytest.importorskip("alphaapollo.native_runtime")
from alphaapollo.reasoning.agents import AgentTurn  # noqa: E402


@pytest.fixture
def population():
    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    plan = SamplingPlan("round", policy, ("task",), 2, 8, 0.8, 23)
    provenance = Provenance(
        "actual-model",
        "actual-tokenizer",
        *(policy.weights_digest, policy.tokenizer_digest, policy.chat_template_digest),
        actor="policy",
    )
    results = {}
    for sample in range(2):
        turns = []
        for index in range(2):
            request = GenerationRequest(
                f"sample-{sample}-turn-{index}",
                "actual-model",
                ({"role": "user", "content": "training input"},),
                SamplingOptions(0.8, 8),
                group_id=f"group-turn-{index}",
                sample_id=sample,
            )
            response = GenerationResponse(
                request.request_id,
                "answer",
                group_id=request.group_id,
                sample_id=sample,
                finish_reason="stop",
                prompt_token_ids=(10, 11 + index),
                response_token_ids=(20, 21 + sample),
                response_logprobs=(-0.2, -0.3),
                provenance=provenance,
            )
            transition = EnvironmentTransition(
                "observation",
                17.0,
                index == 1,
                success=sample == 1 if index == 1 else None,
                termination_reason="completed" if index == 1 else None,
                metadata={"private_observation": "not a training field"},
            )
            turns.append(AgentTurn(index, request, response, transition))
        results[("task", sample)] = runtime.AgentResult(
            "task",
            "answer",
            tuple(turns),
            "completed",
            metadata={"private": "not projected"},
        )
    return {
        "plan": plan,
        "results": results,
        "scores": {("task", 0): (0.0, False), ("task", 1): (1.0, True)},
        "expected_provenance": provenance,
        "algorithm": "grpo",
    }


def alter_response(population, **changes):
    results = population["results"]
    result = results[("task", 0)]
    first, last = result.turns
    results[("task", 0)] = replace(
        result,
        turns=(
            replace(first, generation_response=replace(first.generation_response, **changes)),
            last,
        ),
    )


def test_native_samples_round_trip_and_use_shared_verl_projection(population):
    population["results"] = dict(reversed(list(population["results"].items())))
    batch = project_training_batch(**population)
    assert [s.sample_index for s in batch.samples] == [0, 1]
    assert [(s.reward, s.success) for s in batch.samples] == [(0.0, False), (1.0, True)]
    assert len(batch.samples[0].turns) == 2
    turn = batch.samples[0].turns[0]
    assert turn.response_token_ids == (20, 21)
    assert turn.response_mask == (1, 1)
    assert turn.behavior_log_probs == (-0.2, -0.3)
    assert TrainingBatch.from_dict(batch.to_dict()) == batch
    assert "private" not in str(batch.to_dict())
    row = build_rollout_row(
        prompt_ids=turn.prompt_token_ids,
        response_ids=turn.response_token_ids,
        response_mask=turn.response_mask,
        prompt_length=4,
        response_length=4,
        pad_token_id=0,
        response_logprobs=turn.behavior_log_probs,
    )
    assert row["responses"] == [20, 21, 0, 0]
    assert row["response_mask"] == [1, 1, 0, 0]


@pytest.mark.parametrize("algorithm", ["grpo", "codapo", "rewardflow", "opd"])
def test_missing_logprobs_rejected_for_on_policy(population, algorithm):
    alter_response(population, response_logprobs=None)
    population["algorithm"] = algorithm
    with pytest.raises(ValueError, match="native behavior log probabilities"):
        project_training_batch(**population)


def test_sft_does_not_fabricate_missing_logprobs(population):
    alter_response(population, response_logprobs=None)
    population["algorithm"] = "sft"
    batch = project_training_batch(**population)
    assert batch.samples[0].turns[0].behavior_log_probs is None


@pytest.mark.parametrize("field", ["results", "scores"])
@pytest.mark.parametrize("mode", ["missing", "unexpected", "boolean_index"])
def test_exact_population_required(population, field, mode):
    values = population[field]
    if mode == "missing":
        del values[("task", 0)]
    elif mode == "unexpected":
        values[("other", 0)] = values[("task", 0)]
    else:
        values[("task", False)] = values.pop(("task", 0))
    with pytest.raises(ValueError, match="exactly the requested task/sample groups"):
        project_training_batch(**population)


@pytest.mark.parametrize(
    "changes",
    [
        {"prompt_token_ids": None},
        {"response_token_ids": None},
        {"response_token_ids": (), "response_logprobs": ()},
        {"finish_reason": "length"},
        {"finish_reason": None},
        {"provenance": None},
        {"request_id": "different"},
        {"sample_id": 1},
        {"sample_id": False},
        {"group_id": "different"},
    ],
)
def test_incomplete_or_mismatched_native_turns_rejected(population, changes):
    alter_response(population, **changes)
    with pytest.raises(ValueError):
        project_training_batch(**population)


@pytest.mark.parametrize(
    "field", ["weights_version", "tokenizer_fingerprint", "chat_template_fingerprint", "actor"]
)
def test_expected_provenance_must_bind_content_identities(population, field):
    population["expected_provenance"] = replace(population["expected_provenance"], **{field: ""})
    with pytest.raises(ValueError, match="content identities"):
        project_training_batch(**population)


def test_mixed_policy_rejected(population):
    alter_response(
        population, provenance=replace(population["expected_provenance"], weights_version="d" * 64)
    )
    with pytest.raises(ValueError, match="provenance differs"):
        project_training_batch(**population)


@pytest.mark.parametrize("mode", ["empty", "truncated", "unfinished", "wrong_task", "wrong_final"])
def test_only_complete_selected_results(population, mode):
    result = population["results"][("task", 0)]
    if mode == "empty":
        result = replace(result, turns=())
    elif mode == "wrong_task":
        result = replace(result, task_id="another-task")
    elif mode == "wrong_final":
        result = replace(result, final_text="not the captured final response")
    elif mode == "truncated":
        first, last = result.turns
        result = replace(
            result,
            turns=(
                first,
                replace(
                    last,
                    generation_response=replace(last.generation_response, finish_reason="length"),
                ),
            ),
        )
    else:
        first, last = result.turns
        result = replace(
            result,
            turns=(
                first,
                replace(
                    last,
                    environment_transition=replace(
                        last.environment_transition,
                        done=False,
                        success=None,
                        termination_reason=None,
                    ),
                ),
            ),
        )
    population["results"][("task", 0)] = result
    with pytest.raises(ValueError):
        project_training_batch(**population)


def test_reused_generation_rejected(population):
    result = population["results"][("task", 0)]
    first, last = result.turns
    last = replace(
        last,
        generation_request=replace(
            last.generation_request, request_id=first.generation_request.request_id
        ),
        generation_response=replace(
            last.generation_response, request_id=first.generation_response.request_id
        ),
    )
    population["results"][("task", 0)] = replace(result, turns=(first, last))
    with pytest.raises(ValueError, match="reused"):
        project_training_batch(**population)


@pytest.mark.parametrize("field, value", [("temperature", 1.0), ("max_tokens", 7)])
def test_sampling_mismatch_rejected(population, field, value):
    result = population["results"][("task", 0)]
    first, last = result.turns
    request = first.generation_request
    first = replace(
        first,
        generation_request=replace(request, sampling=replace(request.sampling, **{field: value})),
    )
    population["results"][("task", 0)] = replace(result, turns=(first, last))
    with pytest.raises(ValueError, match="sampling settings"):
        project_training_batch(**population)


@pytest.mark.parametrize("version", [None, True, 2])
def test_runtime_version_checked_before_projection(population, monkeypatch, version):
    monkeypatch.setattr(runtime, "NATIVE_RUNTIME_API_VERSION", version)
    with pytest.raises(RuntimeError, match="API version 1"):
        project_training_batch(**population)
