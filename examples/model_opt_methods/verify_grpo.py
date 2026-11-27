"""Two real GRPO rounds using Diana sampling and native verl actor updates.

Run only on an explicitly selected idle GPU in the isolated training environment:
    CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_grpo.py /absolute/new/output
"""

import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from verify_sampling import create_tiny_checkpoint

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.runtime.provenance import verify_runtime
from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


def verify_numeric_boundary(job, rounds, baseline):
    from omegaconf import OmegaConf
    from verl.trainer.ppo.core_algos import (
        compute_grpo_outcome_advantage,
        compute_policy_loss_vanilla,
    )
    from verl.utils.config import omega_conf_to_dataclass

    from alphahebe.optimization.lifecycle.contracts.sampling import TrainingBatch

    reports = []
    actor_config = omega_conf_to_dataclass(
        OmegaConf.load(job / "resolved-config.yaml").actor_rollout_ref.actor
    )
    for step, record in enumerate(rounds, 1):
        assert record["step"] == step
        with np.load(job / f"numeric-step-{step}.npz", allow_pickle=False) as saved:
            values = dict(saved)
        mask = torch.from_numpy(values["response_mask"])
        rewards = torch.from_numpy(values["token_level_rewards"])
        advantages = torch.from_numpy(values["advantages"])
        native, _ = compute_grpo_outcome_advantage(rewards, mask, values["uid"])
        assert torch.equal(native, advantages), "advantage differs from native GRPO"
        for group in np.unique(values["uid"]):
            selected = values["uid"] == group
            assert selected.sum() == 16
            scores = rewards[selected].sum(-1)
            assert scores.min() < scores.max(), "each smoke group must have learning signal"
        old = torch.from_numpy(values["old_log_probs"])
        loss, _ = compute_policy_loss_vanilla(old, old, advantages, mask, config=actor_config)
        assert abs(loss.item()) < 1e-6 and torch.count_nonzero(advantages) > 0
        batch = TrainingBatch.from_dict(
            json.loads((job / "sampling" / f"step-{step}" / "batch.json").read_text())
        )
        snapshot = (
            baseline
            if step == 1
            else ModelCheckpoint.from_dict(
                json.loads((job / "models" / f"step-{step - 1}.json").read_text())
            )
        )
        model, _ = load_checkpoint(snapshot)
        errors = []
        for index, sample in enumerate(batch.samples):
            turn = sample.turns[0]
            assert values["prompts"][index, -len(turn.prompt_token_ids) :].tolist() == list(
                turn.prompt_token_ids
            )
            assert values["responses"][index, : len(turn.response_token_ids)].tolist() == list(
                turn.response_token_ids
            )
            assert int(mask[index].sum()) == len(turn.response_token_ids)
            ids = torch.tensor([turn.prompt_token_ids + turn.response_token_ids])
            with torch.inference_mode():
                logits = (
                    model(ids, attention_mask=torch.ones_like(ids))
                    .logits[0, len(turn.prompt_token_ids) - 1 : -1]
                    .float()
                )
            probabilities = (
                torch.log_softmax(logits / batch.plan.temperature, -1)
                .gather(-1, torch.tensor(turn.response_token_ids).unsqueeze(-1))
                .squeeze(-1)
            )
            errors.append(
                (probabilities - old[index, : len(turn.response_token_ids)]).abs().max().item()
            )
        assert max(errors) < 0.05, "live actor likelihoods do not match the saved sampling policy"
        del model
        reports.append(
            {
                "step": step,
                "native_advantage_exact": True,
                "token_mask_exact": True,
                "same_policy_checkpoint_logprob_max_error": max(errors),
                "initial_native_policy_loss": loss.item(),
            }
        )
    return reports


def verify_policy_rounds(rounds, baseline, candidate):
    """Require the two sampled policies and final updated policy to be distinct."""
    assert len(rounds) == 2 and [record["step"] for record in rounds] == [1, 2]
    assert rounds[0]["policy"] == asdict(baseline.policy)
    assert rounds[0]["policy"] != rounds[1]["policy"]
    assert rounds[1]["policy"] != asdict(candidate.policy)


def main():
    verify_runtime()
    if "CUDA_VISIBLE_DEVICES" not in os.environ or torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one idle GPU explicitly")
    output = Path(sys.argv[1]).absolute()
    output.mkdir(parents=True, exist_ok=False)
    # Head dimension 64 is supported by vLLM's inference kernels.
    baseline = create_tiny_checkpoint(output / "baseline", hidden_size=128, num_attention_heads=2)
    plan = SamplingPlan("grpo-round", baseline.policy, ("train-red", "train-blue"), 16, 1, 1.0, 23)
    training = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "task_retries": 0,
            "benchmark_config": {
                "problems": [
                    {"id": "train-red", "problem": "choose red", "answer": "red"},
                    {"id": "train-blue", "problem": "choose blue", "answer": "blue"},
                ]
            },
        },
        timeout_seconds=180,
    )
    request = {
        "checkpoint": asdict(baseline),
        "sampling_plan": asdict(plan),
        "training_envelope": asdict(training),
        "output_dir": str(output / "grpo-job"),
        "total_steps": 2,
        "learning_rate": 0.001,
        "micro_batch_size": 8,
        "max_prompt_tokens": 64,
    }
    request_path = output / "request.json"
    request_path.write_text(json.dumps(request))
    with (output / "training.log").open("x") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "alphahebe.backends.verl.on_policy.grpo", str(request_path)],
            cwd=output,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            if process.wait(timeout=900) != 0:
                raise RuntimeError(f"native GRPO failed; inspect {output / 'training.log'}")
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    verify_result(output)


def verify_result(output):
    baseline = ModelCheckpoint.from_dict(
        json.loads((output / "request.json").read_text())["checkpoint"]
    )
    result = json.loads((output / "grpo-job/result.json").read_text())
    candidate = ModelCheckpoint.from_dict(result["checkpoint"])
    rounds = result["rounds"]
    numeric = verify_numeric_boundary(output / "grpo-job", rounds, baseline)
    verify_policy_rounds(rounds, baseline, candidate)
    for record in rounds:
        assert min(record["rewards"]) < max(record["rewards"]), "degenerate reward smoke"
    before, _ = load_checkpoint(baseline)
    after, _ = load_checkpoint(candidate)
    delta = max(
        (after.state_dict()[key].float() - value.float()).abs().max().item()
        for key, value in before.state_dict().items()
    )
    assert delta > 0, "native GRPO did not change actual model weights"
    report = {
        "status": "passed",
        "algorithm": "grpo",
        "rounds": rounds,
        "maximum_parameter_change": delta,
        "native_metrics": result["metrics"],
        "numeric_boundary": numeric,
        "runtime": result["runtime"],
        "candidate_policy": asdict(candidate.policy),
        "scope": "numeric two-round GRPO; promotion/replay requires separate lifecycle checks",
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify":
        verify_result(Path(sys.argv[2]))
    else:
        main()
