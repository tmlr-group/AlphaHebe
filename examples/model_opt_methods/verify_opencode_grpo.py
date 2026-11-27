"""Bounded real OpenCode multi-turn GRPO smoke, cached model/image and one idle GPU.

Two full sampling/update rounds; no reward filtering, forced answers or fallback.
The toy color reward tests credit flow, not benchmark improvement.
"""

import argparse
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.integrations.bindings.huggingface import capture_checkpoint, load_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TrainingBatch
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest


def verify(output):
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    job = output / "jobs" / "multiturn"
    request = ModelTrainingRequest.from_dict(json.loads((job / "job.json").read_text())["request"])
    native = job / "native"
    result = json.loads((native / "result.json").read_text())
    reports = []
    for round_record in result["rounds"]:
        step = round_record["step"]
        batch = TrainingBatch.from_dict(
            json.loads((native / "sampling" / f"step-{step}" / "batch.json").read_text())
        )
        assert all(len(sample.turns) >= 2 for sample in batch.samples), (
            "not real multi-turn sampling"
        )
        with np.load(native / f"numeric-step-{step}.npz", allow_pickle=False) as saved:
            values = dict(saved)
        episodes = round_record["episodes"]
        episode_adv, _ = compute_grpo_outcome_advantage(
            torch.tensor([[ep["reward"]] for ep in episodes]),
            torch.ones(len(episodes), 1),
            np.array([ep["group_id"] for ep in episodes]),
        )
        assert torch.count_nonzero(episode_adv), (
            "degenerate real reward group; no learning evidence"
        )
        index = 0
        for sample, ep, advantage in zip(batch.samples, episodes, episode_adv, strict=True):
            for turn_index, turn in enumerate(sample.turns):
                count = len(turn.response_token_ids)
                assert values["traj_uid"][index] == ep["trajectory_id"]
                assert values["turn_index"][index] == turn_index
                assert values["prompts"][index, -len(turn.prompt_token_ids) :].tolist() == list(
                    turn.prompt_token_ids
                )
                assert values["responses"][index, :count].tolist() == list(turn.response_token_ids)
                mask = values["response_mask"][index]
                assert mask[:count].tolist() == list(turn.response_mask) and not mask[count:].any()
                assert np.array_equal(values["advantages"][index], advantage.item() * mask)
                assert np.allclose(
                    values["rollout_log_probs"][index, :count], turn.behavior_log_probs, atol=1e-7
                )
                assert (
                    abs(
                        values["token_level_rewards"][index].sum()
                        - (sample.reward if turn_index == len(sample.turns) - 1 else 0)
                    )
                    < 1e-6
                )
                index += 1
        assert index == len(values["traj_uid"])
        reports.append(
            {
                "step": step,
                "trajectories": len(batch.samples),
                "native_rows": index,
                "rewards": round_record["rewards"],
                "native_episode_advantage_exact": True,
                "token_masks_and_likelihoods_exact": True,
                "policy_publication": round_record["policy_publication"],
            }
        )
    assert len(reports) == 2
    assert result["rounds"][0]["policy"] != result["rounds"][1]["policy"]
    from alphahebe.artifacts.model import ModelCheckpoint

    before, _ = load_checkpoint(request.checkpoint)
    after, _ = load_checkpoint(ModelCheckpoint.from_dict(result["checkpoint"]))
    delta = max(
        (after.state_dict()[key].float() - value.float()).abs().max().item()
        for key, value in before.state_dict().items()
    )
    assert delta > 0, "no actual parameter update"
    report = {
        "status": "passed",
        "rounds": reports,
        "maximum_parameter_change": delta,
        "metrics": result["metrics"],
        "runtime": result["runtime"],
        "scope": "real tool-use on-policy training smoke, not improvement or promotion evidence",
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--controller-image")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.absolute()
    if args.verify_only:
        verify(output)
        return
    if args.model is None or args.controller_image is None:
        parser.error("--model and --controller-image are required for training")
    import sys

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    shutil.copytree(args.model, output / "baseline", symlinks=False)
    checkpoint = capture_checkpoint(output / "baseline")
    harness = ModelHarnessConfig(
        "hebe_opencode",
        config={
            "inference_python": sys.executable,
            "controller_image": args.controller_image,
            "max_model_len": 8192,
            "max_model_calls": 6,
            "timeout": 180,
            "system_prompt": "You must use bash to execute the requested command before answering. "
            "Work only in the task directory, never access the network. "
            "Follow the requested final answer format.",
        },
    )
    training = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "max_concurrent": 1,
            "task_retries": 0,
            "benchmark_config": {
                "problems": [
                    {
                        "id": "tool-color",
                        "problem": "First call bash to execute the command pwd. "
                        "Wait for the tool output. Then freely choose either red or blue "
                        "with equal preference. Both are allowed. Reply only red or blue.",
                        "answer": "blue",
                    }
                ]
            },
        },
        timeout_seconds=900,
    )
    plan = SamplingPlan("opencode-grpo", checkpoint.policy, ("tool-color",), 8, 128, 1.0, args.seed)
    # Each native per-call minibatch updates the actor. Keep this small-sample
    # smoke conservative: larger steps can destroy tool completion before round 2.
    request = ModelTrainingRequest("grpo", checkpoint, plan, 2, 1e-8, 1, 8064)
    trainer = VerlTrainingBackend(
        sys.executable,
        output / "jobs",
        training,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        harness=harness,
        timeout_seconds=1800,
        library_path=os.environ.get("LD_LIBRARY_PATH"),
    )
    result = trainer.train(request, job_id="multiturn")
    (output / "training-result.json").write_text(json.dumps(asdict(result), indent=2))
    verify(output)


if __name__ == "__main__":
    main()
