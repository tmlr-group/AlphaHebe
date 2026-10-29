"""Deterministic best-example coverage calculations used by the GEPA Skill."""

from __future__ import annotations

import random


def coverage_frontier(rows: dict[str, dict], *, seed: int) -> dict:
    """Reduce redundant task winners, then draw proportional to task coverage.

    This is GEPA's example-best coverage pool, not an ordinary nondominated
    vector frontier. Equal aggregate scores use lexical candidate IDs to make
    the reduction portable rather than relying on Python set iteration order.
    """
    if not rows:
        return {"members": [], "coverage": {}, "sampled_parent_id": None}
    tasks = set(next(iter(rows.values()))["per_task"])
    if not tasks or any(set(row["per_task"]) != tasks for row in rows.values()):
        raise ValueError("Frontier candidates require the same nonempty task set")
    winners = {}
    for task in sorted(tasks):
        best = max(row["per_task"][task] for row in rows.values())
        winners[task] = {name for name, row in rows.items() if row["per_task"][task] == best}
    members = set().union(*winners.values())
    for name in sorted(members, key=lambda key: (rows[key]["score"], key)):
        covered = [values for values in winners.values() if name in values]
        if covered and all(len(values & members) > 1 for values in covered):
            members.remove(name)
    weights = {name: sum(name in values for values in winners.values()) for name in sorted(members)}
    selected = random.Random(seed).choices(list(weights), weights=list(weights.values()), k=1)[0]
    return {
        "members": sorted(members),
        "coverage": weights,
        "sampled_parent_id": selected,
    }
