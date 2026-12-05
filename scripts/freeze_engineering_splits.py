"""Freeze deterministic, disjoint engineering Train/Validation/Test inventories."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

SPLITS = ("train", "validation", "test")
COUNTS = {
    "terminal_bench2": (18, 18, 53),
    "swe_bench": (32, 32, 236),
}


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _allocate(groups: dict[str, list[str]], counts: tuple[int, int, int], seed: int):
    total = sum(counts)
    rng = random.Random(seed)
    result = {split: [] for split in SPLITS}
    names = sorted(groups)
    shuffled = {}
    for group in names:
        ids = sorted(groups[group])
        rng.shuffle(ids)
        shuffled[group] = ids
    quotas = {
        split: {group: len(group_ids) * count // total for group, group_ids in shuffled.items()}
        for split, count in zip(SPLITS, counts, strict=True)
    }
    for split, count in zip(SPLITS, counts, strict=True):
        used = {group: sum(quotas[other][group] for other in SPLITS) for group in names}
        candidates = []
        for group in names:
            available = len(shuffled[group]) - used[group]
            if available <= 0:
                continue
            exact = len(shuffled[group]) * count / total
            remainder = exact - quotas[split][group]
            candidates.append((-remainder, group))
        remaining = count - sum(quotas[split].values())
        if remaining > len(candidates):
            raise AssertionError("global split allocation lacks eligible groups")
        for _, group in sorted(candidates)[:remaining]:
            quotas[split][group] += 1
        if sum(quotas[split].values()) != count:
            raise AssertionError("split allocation does not reach its target")

    for group in names:
        ids = shuffled[group]
        if sum(quotas[split][group] for split in SPLITS) != len(ids):
            raise AssertionError("group allocation does not consume the group")
        start = 0
        for split in SPLITS:
            quota = quotas[split][group]
            result[split].extend(ids[start : start + quota])
            start += quota
    for split in SPLITS:
        result[split].sort()
    return result


def _tb2_groups(tasks_dir: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    identities = {}
    for task_dir in sorted(path for path in tasks_dir.iterdir() if path.is_dir()):
        toml_path = task_dir / "task.toml"
        instruction = task_dir / "instruction.md"
        if not toml_path.is_file() or not instruction.is_file():
            continue
        with toml_path.open("rb") as stream:
            data = tomllib.load(stream)
        difficulty = str(data.get("metadata", {}).get("difficulty", "")).strip()
        if not difficulty:
            raise ValueError(f"Terminal-Bench task {task_dir.name} has no difficulty")
        groups[difficulty].append(task_dir.name)
        digest = hashlib.sha256()
        for path in sorted(item for item in task_dir.rglob("*") if item.is_file()):
            digest.update(path.relative_to(task_dir).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        identities[task_dir.name] = digest.hexdigest()
    if len(identities) != 89:
        raise ValueError(f"Expected 89 Terminal-Bench tasks, found {len(identities)}")
    return groups, identities


def _swe_groups(catalog: Path) -> tuple[dict[str, list[str]], dict[str, str], dict]:
    data = json.loads(catalog.read_text())
    rows = data.get("rows")
    if not isinstance(rows, list) or len(rows) != 300:
        raise ValueError("SWE-bench catalog must contain exactly the 300 Lite test rows")
    groups: dict[str, list[str]] = defaultdict(list)
    identities = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("SWE-bench catalog rows must be mappings")
        instance_id = row.get("instance_id")
        repo = row.get("repo")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("SWE-bench row has no instance_id")
        if not isinstance(repo, str) or not repo:
            raise ValueError(f"SWE-bench row {instance_id} has no repo")
        groups[repo].append(instance_id)
        identities[instance_id] = hashlib.sha256(_canonical(row)).hexdigest()
    if len(identities) != len(rows):
        raise ValueError("SWE-bench catalog instance IDs must be unique")
    source = {key: data.get(key) for key in ("dataset", "split") if isinstance(data.get(key), str)}
    return groups, identities, source


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=tuple(COUNTS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks-dir", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.force and (args.output.exists() or args.manifest.exists()):
        raise FileExistsError("refusing to overwrite an existing frozen split")
    if args.benchmark == "terminal_bench2":
        if args.tasks_dir is None:
            parser.error("--tasks-dir is required for terminal_bench2")
        groups, identities = _tb2_groups(args.tasks_dir)
        source = {"tasks_dir": str(args.tasks_dir.resolve())}
    else:
        if args.catalog is None:
            parser.error("--catalog is required for swe_bench")
        groups, identities, source = _swe_groups(args.catalog)
        source["catalog"] = str(args.catalog.resolve())

    counts = COUNTS[args.benchmark]
    splits = _allocate(groups, counts, args.seed)
    if any(len(splits[split]) != count for split, count in zip(SPLITS, counts, strict=True)):
        raise AssertionError("frozen split sizes differ from the study contract")
    if any(
        set(splits[left]) & set(splits[right])
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise AssertionError("frozen splits overlap")
    if set().union(*map(set, splits.values())) != set(identities):
        raise AssertionError("frozen splits do not cover the source inventory")

    _write_json(args.output, splits)
    _write_json(
        args.manifest,
        {
            "schema": "alphahebe.engineering-split-manifest.v1",
            "benchmark": args.benchmark,
            "seed": args.seed,
            "counts": dict(zip(SPLITS, counts, strict=True)),
            "source": source,
            "source_digest": hashlib.sha256(_canonical(identities)).hexdigest(),
            "identities": identities,
            "splits": splits,
        },
    )


if __name__ == "__main__":
    main()
