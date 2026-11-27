"""Verify Self-HPO inputs with real CPU Diana sampling, not training.

Run in an isolated environment with torch and transformers:
    python examples/model_opt_methods/verify_self_hpo.py /absolute/new/output
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from verify_sampling import create_tiny_checkpoint

from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.diana.training.self_hpo import DianaHarnessSampler
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from alphahebe.optimization.methods.model.self_hpo import SelfHPOOptimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    checkpoint = create_tiny_checkpoint(output / "baseline")
    harness = ModelHarnessConfig("hebe_local_model", config={"system_prompt": "choose color"})
    plan = SamplingPlan(
        "self-hpo-initial", checkpoint.policy, ("task-red", "task-blue"), 2, 4, 0.9, 23
    )
    binding = SelfHPOOptimizer(
        ModelTrainingRequest("grpo", checkpoint, plan, 1, 1e-6, 2, 128),
        harness,
        search_task_ids=("task-red",),
        mutable_fields=("system_prompt",),
        validation_task_ids=("validation-task",),
        test_task_ids=("test-task",),
    )
    inputs = binding.prepare_inputs()
    (output / "inputs.json").write_text(json.dumps(inputs, indent=2))
    envelope = harness.envelope(
        EvaluationEnvelope(
            {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "task_retries": 0,
                "benchmark_config": {
                    "problems": [
                        {"id": "task-red", "problem": "choose red", "answer": "red"},
                        {"id": "task-blue", "problem": "choose blue", "answer": "blue"},
                    ]
                },
            },
            timeout_seconds=180,
        )
    )
    sampler = DianaHarnessSampler(output / "private", envelope, "cpu")
    batch = sampler.sample(checkpoint, harness, plan)
    report = binding.verify_sampling(batch, harness_digest=harness.digest)
    repeated = sampler.sample(checkpoint, harness, plan)
    if repeated != batch:
        raise RuntimeError("identical sampling inputs produced different native captures")
    if any(sample.success is None for sample in batch.samples):
        raise RuntimeError("Diana did not return explicit per-sample scoring")
    model, _ = load_checkpoint(checkpoint)
    errors = []
    with torch.inference_mode():
        for sample in batch.samples:
            for turn in sample.turns:
                context = list(turn.prompt_token_ids)
                for token, behavior in zip(
                    turn.response_token_ids, turn.behavior_log_probs, strict=True
                ):
                    ids = torch.tensor([context], dtype=torch.long)
                    logits = model(
                        ids, attention_mask=torch.ones_like(ids), use_cache=False
                    ).logits[0, -1]
                    actual = torch.log_softmax(logits.float() / plan.temperature, -1)[token]
                    errors.append(abs(actual.item() - behavior))
                    context.append(token)
    if not errors or max(errors) > 1e-6:
        raise RuntimeError("captured log probabilities differ from actual checkpoint probabilities")
    checkpoint.verify()
    report.update(
        scope="Self-HPO step 1: input binding and native Diana sampling only",
        maximum_logprob_error=max(errors),
        repeated_sampling_identical=True,
        scored_samples=len(batch.samples),
        torch=torch.__version__,
        training_updates=0,
    )
    (output / "batch.json").write_text(json.dumps(batch.to_dict(), indent=2))
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
