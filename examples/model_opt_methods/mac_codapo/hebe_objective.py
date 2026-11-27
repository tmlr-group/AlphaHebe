"""Compute CoDaPO advantages and paired dispatch with the actual Hebe port."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from verl import DataProto

from alphahebe.backends.verl.on_policy.codapo import CoDaPOLearning
from alphahebe.optimization.methods.model.codapo import CoDaPOConfig


def main():
    capture_path, oracle_path = map(Path, sys.argv[1:])
    capture = json.loads(capture_path.read_text())
    steps = capture["steps"]
    config = CoDaPOConfig(**capture["codapo"])
    learning = CoDaPOLearning(config)

    expected_hash = "cd3914dbe8fa0d62f75803fd53c351f563f63c992f8a2d44ac06d9663bb21ca5"
    if hashlib.sha256(oracle_path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Apollo v2 oracle differs from the pinned reference")
    spec = importlib.util.spec_from_file_location("apollo_v2_core_algos", oracle_path)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)

    # Reconstruct state on each invocation from the actual recorded trajectories.
    # The odd dispatch is generated only from the already scored even trajectories.
    results = []
    focus_metrics = {}
    for index, step in enumerate(steps):
        rows = step["rows"]
        rewards = torch.tensor([[float(row["success"])] for row in rows])
        mask = torch.ones_like(rewards)
        old = torch.tensor([[row["old_logprob"]] for row in rows])
        groups = np.array([row["group"] for row in rows], dtype=object)
        data = DataProto.from_dict(
            tensors={
                "token_level_rewards": rewards,
                "response_mask": mask,
                "old_log_probs": old,
            },
            non_tensors={
                "uid": groups,
                "task_id": np.array([row["task"] for row in rows], dtype=object),
                "question_key": np.array([row["question"] for row in rows], dtype=object),
                "is_success_terminal": np.array([row["success"] for row in rows], dtype=bool),
            },
        )
        metrics = focus_metrics.copy() if index == 1 else {}
        weighted = learning.compute_advantage(data, index, metrics, normalize=True)
        expected = oracle.compute_codapo_advantage(
            rewards, mask, old, groups, weight_offset=config.weight_offset
        )
        actual = tuple(weighted.batch[name] for name in ("advantages", "returns", "codapo_weights"))
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)
        results.append(
            {
                "advantages": actual[0].flatten().tolist(),
                "weights": actual[2].tolist(),
                "v2_max_abs_error": max(
                    (a - b).abs().max().item() for a, b in zip(actual, expected, strict=True)
                ),
                "metrics": metrics,
            }
        )
        if index == 0:
            question_by_task, selected_questions = learning.selection
            task_ids = step["dispatch"]
            duplicate = DataProto.from_dict(
                tensors={"dummy_tensor": torch.zeros(len(task_ids), 1)},
                non_tensors={
                    "task_id": np.array(task_ids, dtype=object),
                    "uid": np.array([f"odd-{i}" for i in range(len(task_ids))], dtype=object),
                },
            )
            focus = learning.before_rollout(duplicate, 1, focus_metrics)
            results[-1]["selected"] = [
                task for task in task_ids if question_by_task[task] in selected_questions
            ]
            results[-1]["odd_dispatch"] = focus.non_tensor_batch["task_id"].tolist()
    print(json.dumps(results[-1], allow_nan=False))


if __name__ == "__main__":
    main()
