"""Replay MLX-captured RewardFlow turns through Hebe and compare the Apollo oracle."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from verl import DataProto

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.backends.verl.on_policy.rewardflow import (
    attach_rewardflow_rows,
    prepare_rewardflow,
    rewardflow_advantage,
)
from alphahebe.integrations.diana.training.rewardflow import SCHEMA, project_rewardflow, turn_digest
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.methods.model.rewardflow.config import RewardFlowConfig


def replay(root):
    report = {}
    for arm in ("decay", "pagerank", "bfs_ppr"):
        for step in (0, 1):
            directory = root / arm
            payload = json.loads((directory / f"step-{step}.input.json").read_text())
            reference = json.loads((directory / f"step-{step}.oracle.json").read_text())
            policy = PolicyIdentity(payload["input_sha256"], "b" * 64, "c" * 64)
            task_ids = tuple(
                dict.fromkeys(episode[0]["uid"] for episode in payload["trajectories"])
            )
            plan = SamplingPlan(str(step), policy, task_ids, 48, 1, 1.0, 52)
            records, samples, ids, trajectories = [], [], [], []
            counts = Counter()
            for i, (episode, success) in enumerate(
                zip(payload["trajectories"], payload["successes"], strict=True)
            ):
                task = episode[0]["uid"]
                sample_index = counts[task]
                counts[task] += 1
                turns = tuple(
                    TokenTurn(
                        tuple(payload[f"{order}_prompt_tokens"][i]),
                        (payload["actions"][j][i],),
                        (payload["response_mask"][i][j],),
                        (payload["behavior_logprobs"][i][j],),
                    )
                    for j, order in enumerate(("first", "second"))
                )
                samples.append(
                    TrainingSample(
                        str(step),
                        task,
                        sample_index,
                        policy,
                        turns,
                        episode[0]["episode_reward"],
                        success,
                    )
                )
                records.append(
                    {
                        "task_id": task,
                        "sample_index": sample_index,
                        "metadata": {
                            "hebe_rewardflow": {
                                "schema": SCHEMA,
                                "environment": "identity",
                                "turns": [
                                    {
                                        "token_sha256": turn_digest(turn),
                                        "observation": row["anchor_obs"],
                                        "action": row["responses"],
                                        "action_span": [0, 1],
                                        "is_env_action_valid": row["is_env_action_valid"],
                                        "reward": row["rewards"],
                                    }
                                    for row, turn in zip(episode[:2], turns, strict=True)
                                ],
                                "terminal_observation": episode[2]["anchor_obs"],
                            }
                        },
                    }
                )
                ids.extend((task, task))
                trajectories.extend((str(i), str(i)))
            batch = TrainingBatch(plan, samples)
            batch.validate_for("rewardflow")
            settings = RewardFlowConfig(propagation=arm)
            rows, metrics = prepare_rewardflow(
                batch.samples,
                project_rewardflow(records, batch),
                {task: task for task in task_ids},
                settings,
            )
            raw = torch.tensor([[float(row[3]) if i % 2 else 0.0] for i, row in enumerate(rows)])
            native = DataProto.from_dict(
                {
                    "rm_scores": raw,
                    "token_level_rewards": raw,
                    "response_mask": torch.ones_like(raw),
                },
                {
                    "uid": np.array(ids, dtype=object),
                    "traj_uid": np.array(trajectories, dtype=object),
                },
            )
            attach_rewardflow_rows(native, rows)
            rewardflow_advantage(native, settings)
            checks = {
                actual: float(
                    np.max(np.abs(native.batch[key].flatten().numpy() - reference[actual]))
                )
                for actual, key in (
                    ("step_rewards", "step_rewards"),
                    ("advantages", "advantages"),
                    ("sparse_advantages", "rewardflow_episode_advantage"),
                )
            }
            assert max(checks.values()) <= 1e-6 and metrics == reference["metrics"], checks
            assert torch.equal(native.batch["token_level_rewards"], raw)
            report[f"{arm}/{step}"] = {"rows": len(rows), "maximum_errors": checks}
    return report


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
