"""Deterministic engineering split allocation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/data" / "freeze_engineering_splits.py"
SPEC = importlib.util.spec_from_file_location("freeze_engineering_splits", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_grouped_allocation_is_exact_disjoint_and_deterministic() -> None:
    groups = {
        "a": [f"a-{index}" for index in range(10)],
        "b": [f"b-{index}" for index in range(20)],
    }
    counts = (5, 5, 20)
    first = MODULE._allocate(groups, counts, seed=7)
    second = MODULE._allocate(groups, counts, seed=7)
    assert first == second
    assert tuple(len(first[split]) for split in MODULE.SPLITS) == counts
    assert not set(first["train"]) & set(first["validation"])
    assert not set(first["train"]) & set(first["test"])
    assert not set(first["validation"]) & set(first["test"])
    assert set().union(*map(set, first.values())) == {
        *groups["a"],
        *groups["b"],
    }


def test_seed_changes_allocated_members_without_changing_counts() -> None:
    groups = {"a": [f"task-{index}" for index in range(30)]}
    first = MODULE._allocate(groups, (7, 8, 15), seed=1)
    second = MODULE._allocate(groups, (7, 8, 15), seed=2)
    assert first != second
    assert tuple(len(second[split]) for split in MODULE.SPLITS) == (7, 8, 15)
