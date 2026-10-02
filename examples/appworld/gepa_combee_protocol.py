"""Plan the extracted matched AppWorld experiment; no harness execution here."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

PAIR_ORDERS = (("gepa", "combee"), ("combee", "gepa"), ("gepa", "combee"), ("combee", "gepa"))


@dataclass(frozen=True)
class Arm:
    sequence_index: int
    seed: int
    method: str
    config: Path
    arm_root: Path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def planned_arms(root: Path) -> list[Arm]:
    return [
        Arm(
            i + 1,
            seed,
            method,
            root / "plans" / f"{seed}-{method}.json",
            root / "runs" / f"seed-{seed}" / method,
        )
        for i, (seed, method) in enumerate(
            (seed, method) for seed, order in enumerate(PAIR_ORDERS) for method in order
        )
    ]


def optimizer_options(method: str) -> dict:
    if method not in {"gepa", "combee"}:
        raise ValueError("Method must be gepa or combee")
    options = {
        "reflection_strategy": "combee" if method == "combee" else "standard",
        "reflection_minibatch_size": 40,
        "candidate_selection_strategy": "pareto",
        "cache_evaluation": False,
        "evaluation": {"parallel": False, "max_workers": 1},
    }
    if method == "combee":
        options["combee"] = {
            "duplication_factor": 2,
            "batch_reflection": True,
            "require_concurrent_transport": True,
            "retry": {"cache_completed_calls": True, "restore_rng_on_failure": True},
            "batch_controller": {"mode": "fixed", "fixed_size": 40},
        }
    return options


def generate(root: Path, *, data_dir: Path) -> Path:
    """Write reproducible plans, explicitly not executable Diana recipes.

    A future AppWorld Diana adapter consumes these plans; callers can inspect
    them now and analyze already produced official held-out measurements.
    """
    root, data_dir = root.resolve(), data_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    version = manifest.get("appworld_version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Prepared data must record its actual AppWorld version")
    seen: set[str] = set()
    checksums = {}
    for split in ("train", "dev", "test_normal"):
        record = manifest.get("splits", {}).get(split, {})
        path = data_dir / f"{split}.jsonl"
        checksum = sha256_file(path)
        if checksum != record.get("file_sha256"):
            raise ValueError(f"Prepared {split} checksum mismatch")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if any(
            not isinstance(row, dict)
            or not isinstance(row.get("question"), str)
            or not row["question"].strip()
            or row.get("split") != split
            for row in rows
        ):
            raise ValueError(f"Prepared {split} contains invalid public tasks")
        if not rows or len(rows) != record.get("count") or (split == "train" and len(rows) != 90):
            raise ValueError(f"Prepared {split} count mismatch")
        ids = [row.get("task_id") for row in rows]
        if any(not isinstance(value, str) or not value for value in ids):
            raise ValueError("Prepared task identity is missing")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Prepared splits contain duplicate or overlapping task identities")
        seen.update(ids)
        checksums[split] = checksum
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Protocol directory must be empty")
    arms = planned_arms(root)
    for arm in arms:
        arm.config.parent.mkdir(exist_ok=True)
        plan = {
            "schema_version": 2,
            "status": "requires_diana_appworld_adapter",
            "method": "gepa",
            "reflection_variant": arm.method,
            "seed": arm.seed,
            "steps": 20,
            "reflection_call_cap": 140 if arm.method == "combee" else 20,
            "optimizer_config": optimizer_options(arm.method),
            "search_split": "train",
            "promotion_split": "dev",
            "held_out_split": "test_normal",
        }
        arm.config.write_text(json.dumps(plan, indent=2) + "\n")
    sequence = root / "run-sequence.tsv"
    with sequence.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(Arm.__dataclass_fields__)
        writer.writerows(asdict(arm).values() for arm in arms)
    protocol = {
        "schema_version": 2,
        "status": "requires_diana_appworld_adapter",
        "source_commit": "7cbf3a097bc130300b68c50bb8133903e85e509f",
        "appworld_version": version,
        "data_manifest_sha256": sha256_file(manifest_path),
        "split_checksums": checksums,
        "config_checksums": {
            str(arm.config.relative_to(root)): sha256_file(arm.config) for arm in arms
        },
    }
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return sequence


def read_arms(manifest: Path) -> list[Arm]:
    with manifest.resolve().open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    arms = [
        Arm(
            int(r["sequence_index"]),
            int(r["seed"]),
            r["method"],
            Path(r["config"]),
            Path(r["arm_root"]),
        )
        for r in rows
    ]
    expected = [(seed, method) for seed, order in enumerate(PAIR_ORDERS) for method in order]
    if [a.sequence_index for a in arms] != list(range(1, 9)) or [
        (a.seed, a.method) for a in arms
    ] != expected:
        raise ValueError("Manifest does not match the ordered eight-arm design")
    return arms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    print(generate(args.root, data_dir=args.data_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
