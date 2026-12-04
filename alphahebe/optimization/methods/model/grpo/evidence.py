"""Validate and retain the actual GRPO batch immediately before its actor update."""

import math
from pathlib import Path


def record_training_boundary(
    batch, expected: dict, destination: Path, *, max_logprob_error: float = 0.05
) -> dict:
    import numpy as np
    import torch

    if (
        type(max_logprob_error) not in (int, float)
        or not math.isfinite(max_logprob_error)
        or max_logprob_error <= 0
    ):
        raise ValueError("max_logprob_error must be positive and finite")
    mask_values = batch.batch["response_mask"]
    if not torch.all((mask_values == 0) | (mask_values == 1)):
        raise ValueError("GRPO response mask is not binary")
    mask = mask_values.bool()
    old = batch.batch["old_log_probs"]
    rollout = batch.batch["rollout_log_probs"]
    advantage = batch.batch["advantages"]
    if not mask.any() or not all(
        value.shape == mask.shape and torch.isfinite(value[mask]).all()
        for value in (old, rollout, advantage)
    ):
        raise ValueError("GRPO has missing or nonfinite trainable token evidence")
    if torch.count_nonzero(advantage[~mask]):
        raise ValueError("masked tokens must not carry GRPO advantage")
    error = (old[mask] - rollout[mask]).abs().max().item()
    rows = mask.shape[0]
    policies = batch.non_tensor_batch["hebe_policy"]
    provenances = batch.non_tensor_batch["provenance"]
    if len(policies) != rows or any(value != expected["policy"] for value in policies):
        raise ValueError("training batch contains a foreign model checkpoint")
    if len(provenances) != rows or any(
        value["weights_version"] != expected["policy_publication"] for value in provenances
    ):
        raise ValueError("training batch contains a stale rollout publication")
    arrays = {
        key: batch.batch[key].detach().cpu().numpy()
        for key in (
            "prompts",
            "responses",
            "response_mask",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "rollout_log_probs",
            "advantages",
            "token_level_rewards",
        )
    }
    for key in (
        "step_rewards",
        "step_rewards_abs",
        "rewardflow_episode_reward",
        "rewardflow_episode_advantage",
        "rewardflow_step_advantage",
        "teacher_ids",
        "teacher_logprobs",
    ):
        if key in batch.batch:
            arrays[key] = batch.batch[key].detach().cpu().numpy()
    arrays["uid"] = np.asarray(batch.non_tensor_batch["uid"], dtype=str)
    if "unreplayed_log_probs" in batch.batch:
        control = batch.batch["unreplayed_log_probs"]
        if control.shape != mask.shape or not torch.isfinite(control[mask]).all():
            raise ValueError("unreplayed control logprobs must be finite and token aligned")
        arrays["unreplayed_log_probs"] = control.detach().cpu().numpy()
    if "traj_uid" in batch.non_tensor_batch:
        arrays["traj_uid"] = np.asarray(batch.non_tensor_batch["traj_uid"], dtype=str)
        arrays["turn_index"] = np.asarray(batch.non_tensor_batch["turn_index"], dtype=np.int64)
    if "codapo_weights" in batch.batch:
        arrays["codapo_weights"] = batch.batch["codapo_weights"].detach().cpu().numpy()
        for key in ("task_id", "question_key"):
            arrays[key] = np.asarray(batch.non_tensor_batch[key], dtype=str)
        arrays["is_success_terminal"] = np.asarray(
            batch.non_tensor_batch["is_success_terminal"], dtype=bool
        )
    with destination.open("xb") as target:
        np.savez_compressed(target, **arrays)
    # Retain finite, identity-validated rejected rows for private diagnosis too.
    # A numeric capture alone is not a successful update or training receipt.
    if error > max_logprob_error:
        raise ValueError(
            f"rollout/old-policy logprob disagreement exceeds {max_logprob_error}: {error}"
        )
    differences = (old[mask] - rollout[mask]).abs().float()
    ratios = (old[mask] - rollout[mask]).float().exp()
    return {
        "hebe/max_rollout_old_logprob_error": error,
        "hebe/mean_rollout_old_logprob_error": differences.mean().item(),
        "hebe/p99_rollout_old_logprob_error": differences.quantile(0.99).item(),
        "hebe/fraction_logprob_error_gt_005": (differences > 0.05).float().mean().item(),
        "hebe/max_rollout_old_importance_ratio": ratios.max().item(),
        "hebe/min_rollout_old_importance_ratio": ratios.min().item(),
        "hebe/route_conditioned_logprobs": float("rollout_routes" in expected),
        **(
            {
                "hebe/max_unreplayed_rollout_error": (control[mask] - rollout[mask])
                .abs()
                .max()
                .item()
            }
            if "unreplayed_log_probs" in batch.batch
            else {}
        ),
        "hebe/rollout_logprob_error_limit": float(max_logprob_error),
        "hebe/strict_rollout_logprob_check_passed": float(error <= 0.05),
        "hebe/nonzero_advantage_tokens": int(torch.count_nonzero(advantage[mask])),
    }
