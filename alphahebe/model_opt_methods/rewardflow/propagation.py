# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (RewardFlow) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Reward propagation over the state-transition graph."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping

import networkx as nx

Transition = tuple[int, str, int, float, float]


def _build_graph(transitions: Iterable[Transition]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for src, action, dst, _src_reward, _dst_reward in transitions:
        graph.add_edge(src, dst, action=action, label=action)
    return graph


def _reward_dict(transitions: Iterable[Transition], *, use_maximum: bool) -> dict[int, float]:
    rewards: dict[int, float] = {}
    for src, _action, dst, src_reward, dst_reward in transitions:
        if use_maximum:
            rewards[src] = max(rewards.get(src, 0.0), float(src_reward))
            rewards[dst] = max(rewards.get(dst, 0.0), float(dst_reward))
        else:
            rewards.setdefault(src, float(src_reward))
            rewards.setdefault(dst, float(dst_reward))
    return rewards


def get_personalization(
    transitions: Iterable[Transition],
    *,
    success_nodes: Collection[int] | None = None,
) -> dict[int, float] | None:
    """Return PageRank personalization for explicit task-success terminals."""

    rewards = _reward_dict(transitions, use_maximum=True)
    if success_nodes is None:
        # Compatibility for standalone callers using upstream RewardFlow's
        # reward-annotated transition format. Hebe's live path supplies explicit
        # terminal success from the scored Diana trajectory.
        personalization = {node: max(reward, 0.0) for node, reward in rewards.items()}
    else:
        sources = set(success_nodes)
        personalization = {node: float(node in sources) for node in rewards}
    return personalization if sum(personalization.values()) > 0.0 else None


def propagate_reward_decay(
    flat_unique_trajectory: list[Transition],
    gamma: float = 0.95,
    max_iter: int = 500,
    *,
    success_nodes: Collection[int] | None = None,
) -> tuple[nx.DiGraph, dict[int, float]]:
    """Propagate the maximum discounted successor value backwards."""

    graph = _build_graph(flat_unique_trajectory)
    if graph.number_of_nodes() == 0:
        return graph, {}

    if success_nodes is None:
        values = _reward_dict(flat_unique_trajectory, use_maximum=False)
    else:
        sources = set(success_nodes)
        values = {node: float(node in sources) for node in graph.nodes}
    for _ in range(max_iter):
        next_values = values.copy()
        for node in graph.nodes:
            max_value = values[node]
            for _, successor in graph.out_edges(node):
                max_value = max(max_value, gamma * values[successor])
            next_values[node] = max_value
        if next_values == values:
            break
        values = next_values
    return graph, values


def propagate_reward_pagerank(
    flat_unique_trajectory: list[Transition],
    alpha: float = 0.35,
    personalization: Mapping[int, float] | None = None,
    max_iter: int = 500,
) -> tuple[nx.DiGraph, dict[int, float]]:
    """Propagate reward with personalized PageRank normalized to ``[0, 10]``."""

    graph = _build_graph(flat_unique_trajectory)
    if graph.number_of_nodes() == 0:
        return graph, {}

    values = nx.pagerank(
        graph,
        alpha=alpha,
        personalization=dict(personalization) if personalization is not None else None,
        max_iter=max_iter,
    )
    min_value = min(values.values())
    max_value = max(values.values())
    if max_value > min_value:
        values = {
            node: (value - min_value) / (max_value - min_value) * 10.0
            for node, value in values.items()
        }
    else:
        values = {node: 10.0 for node in values}
    return graph, values


def propagate_reward_bfs_ppr(
    flat_unique_trajectory: list[Transition],
    gamma: float = 0.95,
    alpha: float = 0.9,
    lam: float = 1.0,
    personalization: Mapping[int, float] | None = None,
    max_iter: int = 500,
    *,
    success_nodes: Collection[int] | None = None,
) -> tuple[nx.DiGraph, dict[int, float]]:
    """Combine reverse-BFS distance decay and personalized PageRank.

    ``V(s) = gamma ** d(s, success) + lam * PPR(s)``. On AlphaApollo's
    live path, ``success`` is the terminal set derived from ``info['won']``.
    """

    graph = _build_graph(flat_unique_trajectory)
    if graph.number_of_nodes() == 0:
        return graph, {}

    if success_nodes is None:
        rewards = _reward_dict(flat_unique_trajectory, use_maximum=True)
        sources = [node for node, reward in rewards.items() if reward > 0.0]
    else:
        sources = list(success_nodes)
    if sources:
        distances = nx.multi_source_dijkstra_path_length(graph.reverse(copy=False), sources)
    else:
        distances = {}

    _, pagerank = propagate_reward_pagerank(
        flat_unique_trajectory,
        alpha=alpha,
        personalization=personalization,
        max_iter=max_iter,
    )
    values: dict[int, float] = {}
    for node in graph.nodes:
        distance = distances.get(node)
        bfs_value = gamma**distance if distance is not None else 0.0
        values[node] = bfs_value + lam * pagerank.get(node, 0.0)
    return graph, values


def propagate(
    flat_unique_trajectory: list[Transition],
    *,
    mode: str,
    gamma: float,
    alpha: float,
    lam: float,
    max_iter: int,
    success_nodes: Collection[int] | None = None,
) -> tuple[nx.DiGraph, dict[int, float]]:
    """Dispatch one of RewardFlow's propagation modes."""

    if success_nodes is not None and not success_nodes:
        graph = _build_graph(flat_unique_trajectory)
        return graph, {node: 0.0 for node in graph.nodes}

    if mode == "decay":
        return propagate_reward_decay(
            flat_unique_trajectory,
            gamma=gamma,
            max_iter=max_iter,
            success_nodes=success_nodes,
        )

    personalization = get_personalization(
        flat_unique_trajectory,
        success_nodes=success_nodes,
    )
    if mode == "pagerank":
        return propagate_reward_pagerank(
            flat_unique_trajectory,
            alpha=alpha,
            personalization=personalization,
            max_iter=max_iter,
        )
    if mode == "bfs_ppr":
        return propagate_reward_bfs_ppr(
            flat_unique_trajectory,
            gamma=gamma,
            alpha=alpha,
            lam=lam,
            personalization=personalization,
            max_iter=max_iter,
            success_nodes=success_nodes,
        )
    raise ValueError(f"Unknown RewardFlow propagation mode: {mode!r}")
