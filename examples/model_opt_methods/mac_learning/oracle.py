"""CPU witnesses using pinned Apollo, Hebe and verl functions."""

import hashlib
import json
import sys
import types
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch


def rewardflow(payload, source, hashes):
    for name, expected in hashes.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"RewardFlow reference hash mismatch for {name}")
    # Load just the five pinned algorithm modules. Apollo's package entry
    # point also imports its trainer and rollout stack.
    package = types.ModuleType("rewardflow")
    package.__path__ = [str(source)]
    sys.modules["rewardflow"] = package
    from rewardflow.advantage import compute_rewardflow_outcome_advantage
    from rewardflow.config import RewardFlowConfig
    from rewardflow.trajectory import apply_rewardflow_propagation
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    def compute(trajectories, successes, propagation):
        settings = RewardFlowConfig(propagation=propagation)
        metrics = apply_rewardflow_propagation(trajectories, settings, task_success=successes)
        rows = [row for trajectory in trajectories for row in trajectory if row["active_masks"]]
        terminal = torch.tensor([[row["episode_reward"]] for row in rows])
        dense = torch.tensor([row["step_rewards"] for row in rows])
        mask = torch.ones_like(terminal)
        ids = np.array([row["uid"] for row in rows])
        inputs = (
            terminal,
            dense,
            mask,
            np.array([row["anchor_obs"] for row in rows]),
            ids,
            np.array([row["trajectory"] for row in rows]),
        )
        for mode in ("mean_norm", "mean_std_norm"):
            terminal_only, _ = compute_rewardflow_outcome_advantage(
                *inputs, step_advantage_w=0, mode=mode
            )
            expected, _ = compute_grpo_outcome_advantage(
                terminal, mask, ids, norm_adv_by_std_in_grpo=mode == "mean_std_norm"
            )
            torch.testing.assert_close(terminal_only, expected, atol=1e-6, rtol=1e-6)
        values, _, sparse, step = compute_rewardflow_outcome_advantage(
            *inputs, return_components=True
        )
        for trajectory in trajectories:
            acted = [row for row in trajectory if row["active_masks"]]
            if not acted:
                continue
            # Each recorded difference must equal the difference between consecutive potentials.
            previous = acted[0]["step_rewards_abs"] - acted[0]["step_rewards"]
            initial = previous
            for row in acted:
                np.testing.assert_allclose(row["step_rewards_abs"] - previous, row["step_rewards"])
                previous = row["step_rewards_abs"]
            np.testing.assert_allclose(
                sum(row["step_rewards"] for row in acted), previous - initial
            )
        assert torch.isfinite(values).all()
        return {
            "metrics": metrics,
            "dense_nonzero_rows": int(torch.count_nonzero(step)),
            "advantages": values.flatten().tolist(),
            "sparse_advantages": sparse.flatten().tolist(),
            "step_rewards": dense.tolist(),
        }

    result = compute(
        deepcopy(payload["trajectories"]), payload["successes"], payload["propagation"]
    )
    fixture = [
        [
            {
                "uid": "failed",
                "trajectory": "f",
                "anchor_obs": "state",
                "responses": "act",
                "episode_reward": 0.7,
                "rewards": 0.7,
                "active_masks": True,
            }
        ],
        [
            {
                "uid": "won",
                "trajectory": "w",
                "anchor_obs": "state",
                "responses": "act",
                "episode_reward": 0.0,
                "rewards": 0.0,
                "active_masks": True,
            }
        ],
    ]
    for propagation in ("decay", "pagerank", "bfs_ppr"):
        check = compute(deepcopy(fixture), [False, True], propagation)
        assert check["step_rewards"][0] == 0.0 and check["step_rewards"][1] > 0
        assert check["metrics"]["rewardflow/synthetic_terminal_states"] == 2
    return result


def opd(payload):
    from tensordict import TensorDict
    from verl.trainer.distillation.losses import distillation_ppo_loss
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    from verl.utils import tensordict_utils as tu
    from verl.workers.config import (
        ActorConfig,
        DistillationConfig,
        DistillationLossConfig,
    )

    mask = torch.tensor(payload["mask"], dtype=torch.bool)
    current = torch.tensor(payload["current"], requires_grad=True)
    teacher = torch.tensor(payload["teacher"])
    old = torch.tensor(payload["old"])
    rewards = torch.zeros_like(current)
    for i, length in enumerate(mask.sum(-1).tolist()):
        rewards[i, length - 1] = payload["success"][i]
    advantages, _ = compute_grpo_outcome_advantage(rewards, mask, np.array(payload["groups"]))
    width = len(payload["prompts"][0])

    # Native flattened forward layout has a dummy final position per sequence.
    # Put response logprobs in their causal slots and let verl recover them.
    def pack(values):
        rows = [
            torch.cat((row.new_zeros(width - 1), row[:length], row.new_zeros(1)))
            for row, length in zip(values, mask.sum(-1).tolist(), strict=True)
        ]
        offsets = torch.tensor([0, *np.cumsum([len(row) for row in rows])])
        return torch.nested.nested_tensor_from_jagged(torch.cat(rows), offsets)

    data = TensorDict(
        {
            "prompts": torch.tensor(payload["prompts"]),
            "responses": torch.tensor(payload["actions"]),
            "attention_mask": torch.cat(
                (torch.ones(len(mask), width, dtype=torch.bool), mask), dim=-1
            ),
            "response_mask": mask,
            "old_log_probs": old,
            "teacher_logprobs": pack(teacher).unsqueeze(-1),
            "advantages": advantages,
        },
        batch_size=[len(mask)],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None, global_batch_size=None)
    actor = ActorConfig(strategy="fsdp", ppo_micro_batch_size_per_gpu=2, rollout_n=1)
    config = DistillationConfig(
        distillation_loss=DistillationLossConfig(
            loss_mode="k1",
            use_policy_gradient=True,
            use_task_rewards=payload["use_task_rewards"],
            distillation_loss_coef=payload["coefficient"],
        )
    )
    values = {"log_probs": pack(current)}
    total, _ = distillation_ppo_loss(actor, config, values, data)
    (gradients,) = torch.autograd.grad(total, current)
    assert torch.count_nonzero(gradients[~mask]) == 0
    return {
        "total": total.item(),
        "gradient": gradients.tolist(),
        "task_advantages": advantages.tolist(),
    }


def dpo(payload):
    from alphahebe.optimization.methods.model.dpo.objective import (
        sequence_logps,
        sigmoid_dpo_losses,
    )

    def sequence(rows):
        token_logps = torch.nested.as_nested_tensor(
            [torch.tensor(row["logps"]) for row in rows], layout=torch.jagged
        )
        masks = torch.nested.as_nested_tensor(
            [torch.tensor(row["mask"]) for row in rows], layout=torch.jagged
        )
        return sequence_logps(token_logps, masks)

    policy = sequence(payload["policy"])
    reference = sequence(payload["reference"])
    losses, chosen, rejected = sigmoid_dpo_losses(
        policy[0::2],
        policy[1::2],
        reference[0::2],
        reference[1::2],
        beta=payload["beta"],
        label_smoothing=payload["label_smoothing"],
    )
    return {
        "policy": policy.tolist(),
        "reference": reference.tolist(),
        "losses": losses.tolist(),
        "chosen_rewards": chosen.tolist(),
        "rejected_rewards": rejected.tolist(),
    }


def main():
    method, input_path, manifest_path, source = sys.argv[1:]
    payload = json.loads(Path(input_path).read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    if method == "rewardflow":
        result = rewardflow(payload, Path(source), manifest["rewardflow_source_sha256"])
    elif method == "opd":
        result = opd(payload)
    elif method == "dpo":
        from importlib.util import find_spec

        module = find_spec("alphahebe.optimization.methods.model.dpo.objective")
        if (
            hashlib.sha256(Path(module.origin).read_bytes()).hexdigest()
            != manifest["dpo"]["objective_sha256"]
        ):
            raise ValueError("Hebe DPO objective hash differs from the experiment manifest")
        result = dpo(payload)
    else:
        raise ValueError(f"Unknown method {method!r}")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
