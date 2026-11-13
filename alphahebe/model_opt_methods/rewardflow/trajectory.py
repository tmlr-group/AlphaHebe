# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (RewardFlow) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Self-contained trajectory graph construction and reward propagation."""

from __future__ import annotations

from collections import OrderedDict
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from .advantage import to_hashable
from .config import RewardFlowConfig
from .propagation import Transition, propagate
from .state_normalization import (
    clean_transition_sequence,
    environment_action_validities,
    normalize_trajectory,
)


def are_similar(left: str, right: str, threshold: float = 0.95) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        raise ValueError("RewardFlow similarity grouping currently supports text states only")
    return SequenceMatcher(None, left, right).ratio() >= threshold


def extract_unique_states(
    state_sequences: list[list[dict[str, Any]]],
    *,
    use_similarity: bool = False,
    similarity_threshold: float = 0.95,
) -> tuple[list[Any], dict[Any, int], dict[int, Any]]:
    """Deduplicate states, optionally clustering similar text observations."""

    states = [step["state"] for trajectory in state_sequences for step in trajectory]
    if not use_similarity:
        unique_states: list[Any] = []
        state_to_idx: dict[Any, int] = {}
        for state in states:
            key = to_hashable(state)
            if key not in state_to_idx:
                state_to_idx[key] = len(unique_states)
                unique_states.append(state)
        return (
            unique_states,
            state_to_idx,
            {idx: state for idx, state in enumerate(unique_states)},
        )

    clusters: list[list[Any]] = []
    for state in states:
        for cluster in clusters:
            if are_similar(state, cluster[0], similarity_threshold):
                cluster.append(state)
                break
        else:
            clusters.append([state])

    state_to_idx = {}
    for cluster_idx, cluster in enumerate(clusters):
        for state in cluster:
            state_to_idx[to_hashable(state)] = cluster_idx
    return clusters, state_to_idx, dict(enumerate(clusters))


def _build_transitions(
    state_sequences: list[list[dict[str, Any]]],
    action_sequences: list[list[str]],
    validity_sequences: list[list[bool | None]],
    environments: list[str],
    state_to_idx: dict[Any, int],
    idx_to_state: dict[int, Any],
) -> tuple[list[Transition], int]:
    transitions: list[Transition] = []
    invalid_edges_pruned = 0
    grouped = zip(
        state_sequences,
        action_sequences,
        validity_sequences,
        environments,
        strict=True,
    )
    for states, actions, validities, environment in grouped:
        if len(actions) != len(states) - 1 or len(validities) != len(actions):
            raise ValueError(
                "RewardFlow state/action/validity sequence lengths are inconsistent: "
                f"states={len(states)}, actions={len(actions)}, "
                f"validities={len(validities)}"
            )
        raw_transitions: list[Transition] = []
        for row in range(len(states) - 1):
            if validities[row] is False:
                invalid_edges_pruned += 1
                continue
            raw_transitions.append(
                (
                    state_to_idx[to_hashable(states[row]["state"])],
                    actions[row],
                    state_to_idx[to_hashable(states[row + 1]["state"])],
                    float(states[row]["reward"]),
                    float(states[row + 1]["reward"]),
                )
            )

        seen: set[Transition] = set()
        for transition in clean_transition_sequence(raw_transitions, idx_to_state, environment):
            if transition not in seen:
                transitions.append(transition)
                seen.add(transition)
    return transitions, invalid_edges_pruned


def apply_rewardflow_propagation(
    total_batch_list: list[list[dict[str, Any]]],
    settings: RewardFlowConfig,
    *,
    tokenizer: Any = None,
    task_success: list[bool] | None = None,
) -> dict[str, float]:
    """Populate ``step_rewards`` and ``step_rewards_abs`` before collation.

    Environment-specific normalization consumes only fields preserved on the
    trajectory rows. It has no dependency on an environment manager.
    """

    if task_success is not None and len(task_success) != len(total_batch_list):
        raise ValueError(
            "RewardFlow task-success count does not match trajectory count: "
            f"{len(task_success)} != {len(total_batch_list)}"
        )

    if not total_batch_list:
        return {
            "rewardflow/graph_groups": 0.0,
            "rewardflow/graph_states": 0.0,
            "rewardflow/graph_transitions": 0.0,
            "rewardflow/invalid_env_edges_pruned": 0.0,
            "rewardflow/synthetic_terminal_states": 0.0,
            "rewardflow/step_reward_mean": 0.0,
            "rewardflow/step_reward_abs_mean": 0.0,
            "rewardflow/alfworld_inventory_context_rows": 0.0,
            "rewardflow/alfworld_inventory_context_mismatches": 0.0,
            "rewardflow/alfworld_inventory_context_mismatch_rate": 0.0,
            "rewardflow/alfworld_rejected_action_context_rows": 0.0,
            "rewardflow/alfworld_rejected_action_inventory_mismatches": 0.0,
            "rewardflow/alfworld_rejected_action_inventory_mismatch_rate": 0.0,
        }

    state_sequences: list[list[dict[str, Any]]] = []
    action_sequences: list[list[str]] = []
    validity_sequences: list[list[bool | None]] = []
    environments: list[str] = []
    diagnostics: dict[str, int] = {}
    groups: OrderedDict[Any, list[int]] = OrderedDict()
    for trajectory_idx, trajectory in enumerate(total_batch_list):
        if not trajectory:
            raise ValueError("RewardFlow received an empty trajectory")
        uid = to_hashable(trajectory[0]["uid"])
        if any(to_hashable(row["uid"]) != uid for row in trajectory):
            raise ValueError("Every row in a RewardFlow trajectory must share one uid")
        groups.setdefault(uid, []).append(trajectory_idx)
        outcome = None if task_success is None else bool(task_success[trajectory_idx])
        states, actions, environment = normalize_trajectory(
            trajectory,
            tokenizer,
            task_success=outcome,
            diagnostics=diagnostics,
        )
        state_sequences.append(states)
        action_sequences.append(actions)
        validity_sequences.append(environment_action_validities(trajectory, len(actions)))
        environments.append(environment)

    group_models: dict[Any, tuple[dict[Any, int], dict[int, float]]] = {}
    graph_state_count = 0
    graph_transition_count = 0
    invalid_env_edges_pruned = 0
    synthetic_terminal_count = sum(
        bool(state.get("is_synthetic_terminal", False))
        for states in state_sequences
        for state in states
    )
    for uid, trajectory_indices in groups.items():
        grouped_states = [state_sequences[idx] for idx in trajectory_indices]
        grouped_actions = [action_sequences[idx] for idx in trajectory_indices]
        grouped_validities = [validity_sequences[idx] for idx in trajectory_indices]
        grouped_environments = [environments[idx] for idx in trajectory_indices]
        unique_states, state_to_idx, idx_to_state = extract_unique_states(
            grouped_states,
            use_similarity=settings.enable_similarity,
            similarity_threshold=settings.similarity_threshold,
        )
        transitions, pruned_count = _build_transitions(
            grouped_states,
            grouped_actions,
            grouped_validities,
            grouped_environments,
            state_to_idx,
            idx_to_state,
        )
        success_nodes = {
            state_to_idx[to_hashable(state["state"])]
            for states in grouped_states
            for state in states
            if bool(state.get("is_success_terminal", False))
        }
        transition_nodes = {
            node
            for src, _action, dst, _src_reward, _dst_reward in transitions
            for node in (src, dst)
        }
        success_nodes.intersection_update(transition_nodes)
        _graph, values = propagate(
            transitions,
            mode=settings.propagation,
            gamma=settings.gamma,
            alpha=settings.pagerank_alpha,
            lam=settings.bfs_ppr_lambda,
            max_iter=settings.max_iterations,
            success_nodes=success_nodes if task_success is not None else None,
        )
        for state_idx in range(len(unique_states)):
            values.setdefault(state_idx, 0.0)
        group_models[uid] = (state_to_idx, values)
        graph_state_count += len(unique_states)
        graph_transition_count += len(transitions)
        invalid_env_edges_pruned += pruned_count

    propagated: list[float] = []
    propagated_abs: list[float] = []
    for trajectory, states in zip(total_batch_list, state_sequences, strict=True):
        uid = to_hashable(trajectory[0]["uid"])
        state_to_idx, values = group_models[uid]
        initial_idx = state_to_idx[to_hashable(states[0]["state"])]
        previous_value = values[initial_idx]
        deltas: list[float] = []
        absolutes: list[float] = []
        for state in states[1:]:
            state_idx = state_to_idx[to_hashable(state["state"])]
            current_value = values[state_idx]
            absolutes.append(float(current_value))
            deltas.append(
                float(current_value - previous_value)
                if settings.difference
                else float(current_value)
            )
            previous_value = current_value

        for row, step in enumerate(trajectory):
            if row < len(deltas):
                step_reward = deltas[row]
                step_reward_abs = absolutes[row]
            else:
                # With an explicit outcome contract, an unmatched final row is
                # never allowed to reintroduce raw/partial reward as success.
                step_reward = 0.0 if task_success is not None else float(step.get("rewards", 0.0))
                step_reward_abs = step_reward
            step["step_rewards"] = step_reward
            step["step_rewards_abs"] = step_reward_abs
            if bool(step.get("active_masks", True)):
                propagated.append(step_reward)
                propagated_abs.append(step_reward_abs)

    inventory_context_rows = diagnostics.get("alfworld_inventory_context_rows", 0)
    inventory_context_mismatches = diagnostics.get("alfworld_inventory_context_mismatches", 0)
    rejected_action_context_rows = diagnostics.get("alfworld_rejected_action_context_rows", 0)
    rejected_action_inventory_mismatches = diagnostics.get(
        "alfworld_rejected_action_inventory_mismatches", 0
    )

    return {
        "rewardflow/graph_groups": float(len(groups)),
        "rewardflow/graph_states": float(graph_state_count),
        "rewardflow/graph_transitions": float(graph_transition_count),
        "rewardflow/invalid_env_edges_pruned": float(invalid_env_edges_pruned),
        "rewardflow/synthetic_terminal_states": float(synthetic_terminal_count),
        "rewardflow/step_reward_mean": float(np.mean(propagated)) if propagated else 0.0,
        "rewardflow/step_reward_abs_mean": float(np.mean(propagated_abs))
        if propagated_abs
        else 0.0,
        "rewardflow/alfworld_inventory_context_rows": float(inventory_context_rows),
        "rewardflow/alfworld_inventory_context_mismatches": float(inventory_context_mismatches),
        "rewardflow/alfworld_inventory_context_mismatch_rate": (
            float(inventory_context_mismatches / inventory_context_rows)
            if inventory_context_rows
            else 0.0
        ),
        "rewardflow/alfworld_rejected_action_context_rows": float(rejected_action_context_rows),
        "rewardflow/alfworld_rejected_action_inventory_mismatches": float(
            rejected_action_inventory_mismatches
        ),
        "rewardflow/alfworld_rejected_action_inventory_mismatch_rate": (
            float(rejected_action_inventory_mismatches / rejected_action_context_rows)
            if rejected_action_context_rows
            else 0.0
        ),
    }
