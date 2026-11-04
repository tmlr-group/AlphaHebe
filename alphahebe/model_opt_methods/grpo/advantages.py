"""Project native episode-level GRPO advantages onto exact per-call training rows."""

from __future__ import annotations


def episode_advantages(batch, expected, compute_native):
    """Normalize each episode once, never once per turn, using the native estimator.

    Each model call retains its actual context and likelihoods. The final call
    alone carries the episode reward; every response token gets its episode's
    advantage. Token-mean actor loss is retained (not equal-episode loss weighting).
    """
    import numpy as np
    import torch

    episodes = expected["episodes"]
    identities = [episode["trajectory_id"] for episode in episodes]
    if not identities or len(set(identities)) != len(identities):
        raise ValueError("episode identities must be unique and nonempty")
    mask = batch.batch["response_mask"]
    rows = batch.non_tensor_batch["traj_uid"].tolist()
    if set(rows) != set(identities) or len(rows) != sum(ep["turns"] for ep in episodes):
        raise ValueError("training rows do not match the complete sampled episodes")
    first_rows, row_episode = [], [-1] * len(rows)
    for episode_index, episode in enumerate(episodes):
        positions = [i for i, value in enumerate(rows) if value == episode["trajectory_id"]]
        indices = [int(batch.non_tensor_batch["turn_index"][i]) for i in positions]
        if sorted(indices) != list(range(episode["turns"])):
            raise ValueError("episode contains duplicate or missing model calls")
        for i, index in zip(positions, indices, strict=True):
            if batch.non_tensor_batch["uid"][i] != episode["group_id"] or not mask[i].any():
                raise ValueError("episode group changed or a call lost its trainable tokens")
            reward = batch.batch["token_level_rewards"][i]
            expected_reward = episode["reward"] if index == episode["turns"] - 1 else 0.0
            target = torch.zeros_like(reward)
            target[torch.nonzero(mask[i], as_tuple=True)[0][-1]] = expected_reward
            if not torch.equal(reward, target):
                raise ValueError("episode reward must appear only on its final trainable token")
            row_episode[i] = episode_index
        first_rows.append(positions[0])
    # Indexing makes a separate DataProto; never overwrite native rollout masks.
    reduced = batch[np.array(first_rows)]
    reduced.batch["response_mask"] = torch.ones(
        (len(episodes), 1), dtype=mask.dtype, device=mask.device
    )
    reduced.batch["token_level_rewards"] = torch.tensor(
        [[episode["reward"]] for episode in episodes],
        dtype=batch.batch["token_level_rewards"].dtype,
        device=mask.device,
    )
    reduced = compute_native(reduced)
    mapping = torch.tensor(row_episode, device=mask.device)
    for key in ("advantages", "returns"):
        values = reduced.batch[key]
        if values.shape != (len(episodes), 1) or not torch.isfinite(values).all():
            raise ValueError("native GRPO did not produce finite episode advantages")
        batch.batch[key] = values[mapping] * mask
    return batch
