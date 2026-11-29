"""Differentiable Qwen router replay, including checkpointed backward forwards."""

from __future__ import annotations

import torch


def replay_router_output(output, routes):
    logits, _, native_ids = output
    if routes.shape != native_ids.shape:
        raise ValueError("router replay token layout does not match the actor forward")
    covered = (routes >= 0).all(-1)
    if ((routes >= 0).any(-1) != covered).any():
        raise ValueError("partially missing expert choices")
    indices = torch.where(covered[:, None], routes.long(), native_ids)
    if (indices >= logits.shape[-1]).any():
        raise ValueError("replayed expert is outside the model")
    # Only discrete choices are replayed. Gate probabilities and expert weights
    # remain differentiable and are recomputed from the CURRENT actor parameters.
    scores = logits.float().softmax(-1).gather(-1, indices)
    scores = (scores / scores.sum(-1, keepdim=True)).to(logits.dtype)
    return logits, scores, indices
