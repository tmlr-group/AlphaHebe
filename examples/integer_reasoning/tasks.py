"""Constructed public tasks with deterministic, evaluator-only answers.

Task design adapted from AlphaApollo PR #441 (tsrigo), commit ceaba3811afbd.
Keep the split generator identical while measuring Diana's single Pi harness.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from itertools import combinations

FAMILIES = ("arithmetic", "shortest_path", "interval_selection")
CONTRACT = (
    ' Return only a JSON object with integer "answer" and a short string "check". '
    "Do not use Markdown fences."
)


@dataclass(frozen=True)
class Case:
    task_id: str
    lineage_id: str
    family: str
    task: str
    answer: int

    def public(self) -> dict[str, str]:
        return {key: getattr(self, key) for key in ("task_id", "lineage_id", "family", "task")}

    def grade(self, text: str) -> tuple[bool, bool]:
        """Return (correct, schema_valid); never send expected answers to judging."""
        try:
            value = json.loads(text)
        except (TypeError, ValueError):
            return False, False
        valid = (
            isinstance(value, dict)
            and set(value) == {"answer", "check"}
            and type(value["answer"]) is int
            and isinstance(value["check"], str)
            and bool(value["check"].strip())
        )
        return bool(valid and value["answer"] == self.answer), valid


def make_case(family: str, seed: int) -> Case:
    rng = random.Random(seed)
    if family == "arithmetic":
        a, b, c, d, e, f = [rng.randrange(111, 999) for _ in range(6)]
        question = f"Compute exactly (({a} * {b} - {c} * {d}) * {e} + {f}) modulo 997."
        answer = ((a * b - c * d) * e + f) % 997
    elif family == "shortest_path":
        edges = {(i, i + 1): rng.randrange(5, 25) for i in range(7)}
        for i, j in combinations(range(8), 2):
            if rng.random() < 0.6:
                edges[i, j] = rng.randrange(2, 40)
        distance = [0] + [10**9] * 7
        for (i, j), weight in sorted(edges.items()):
            distance[j] = min(distance[j], distance[i] + weight)
        question = (
            "Find the minimum total cost of a directed path from node 0 to node 7. "
            "Edges are [from, to, cost]: "
            + json.dumps([[i, j, weight] for (i, j), weight in sorted(edges.items())])
        )
        answer = distance[7]
    elif family == "interval_selection":
        intervals = []
        for _ in range(9):
            start = rng.randrange(0, 18)
            intervals.append((start, start + rng.randrange(1, 8), rng.randrange(1, 25)))
        answer = 0
        for mask in range(1 << len(intervals)):
            chosen = sorted(item for i, item in enumerate(intervals) if mask & (1 << i))
            if all(left[1] <= right[0] for left, right in zip(chosen, chosen[1:], strict=False)):
                answer = max(answer, sum(item[2] for item in chosen))
        question = (
            "Select non-overlapping half-open intervals [start,end) to maximize total "
            "weight. Return that maximum weight. Intervals are [start,end,weight]: "
            + json.dumps(intervals)
        )
    else:
        raise ValueError(f"unknown task family {family!r}")
    identity = f"{family}-{seed}"
    return Case(identity, identity, family, question + CONTRACT, answer)


def build_splits(
    discovery_per_family: int = 4, heldout_per_family: int = 3
) -> dict[str, list[Case]]:
    if discovery_per_family < 1 or heldout_per_family < 1:
        raise ValueError("split sizes must be positive")
    counts = {
        "discovery": discovery_per_family,
        "search": 2,
        "promotion": 2,
        "heldout": heldout_per_family,
    }
    return {
        split: [
            make_case(family, 100000 * (split_index + 1) + 1000 * family_index + index)
            for family_index, family in enumerate(FAMILIES)
            for index in range(count)
        ]
        for split_index, (split, count) in enumerate(counts.items())
    }
