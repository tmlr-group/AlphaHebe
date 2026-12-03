"""Freeze all 148 cells on gpu-host without touching historical runs or secrets."""

import hashlib
import itertools
import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    text = json.dumps(value, sort_keys=True, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Staged configuration already differs: {path}")
    path.write_text(text)
    path.chmod(0o600)


def main():
    root = Path(sys.argv[1]).resolve()
    old = {
        "pi": Path("/data/release-user/hebe-skydiscover-pi15-retry.ZxbrnrEu"),
        "apollo_pi": Path("/data/release-user/hebe-skydiscover-apollo-pi.kMCleF"),
    }
    tasks = {
        "math": ("circle_packing", "third_autocorr_ineq", "sums_diffs_finite_sets"),
        "ale": tuple(f"ahc{x:03d}" for x in (8, 11, 15, 16, 24, 25, 26, 27, 39, 46)),
    }
    methods = ("fixed_pi", "gepa", "meta_harness", "aflow", "skillopt", "textgrad")
    ale_recipe = read(Path("/data/release-user/hebe-ale-lite18.ktBuD5zt/ale_matched.json"))
    cells = []
    for harness, suite in itertools.product(old, tasks):
        seeds = (0, 1, 2) if suite == "math" else (0,)
        for seed in seeds:
            settings = read(old[harness] / f"settings.seed-{seed}.json")
            if harness == "apollo_pi":
                settings["apollo_pi"]["python"] = str(root / "apollo-env/bin/python")
            settings.update(
                solution_start="best",
                skydiscover_root="/data/release-user/sky-discover-matrix-20261123/sky-clean",
            )
            if suite == "ale":
                settings["solver"].update(
                    max_tool_calls=32,
                    max_turns=33,
                    system_prompt=(
                        "Solve the supplied ALE-Bench programming problem. Write a complete "
                        "C++20 submission to solution.cpp. Use the prior best program and its "
                        "public feedback to improve the result. Compile and check correctness "
                        "when possible."
                    ),
                )
                settings["ale_benchmark"] = ale_recipe["benchmark"]
                settings["ale_scorer"] = ale_recipe["scorer"]
                settings["judge_slots"] = str(root / "judge-slots")
            path = root / "settings" / f"{harness}-{suite}-seed-{seed}.json"
            write(path, settings)
            for task, method in itertools.product(
                tasks[suite], methods if suite == "math" else ("gepa", "meta_harness")
            ):
                identity = f"{harness}-{suite}-{task}-{method}-seed{seed}"
                row = {
                    "suite": suite,
                    "harness": harness,
                    "task": task,
                    "method": method,
                    "seed": seed,
                }
                cell = {
                    "id": identity,
                    "row": row,
                    "settings_file": str(path),
                    "credential_file": str(old[harness] / "credentials.json"),
                    "output": str(root / "runs" / identity),
                }
                write(root / "cells" / (identity + ".json"), cell)
                cells.append(cell)
    if len(cells) != 148 or len({c["id"] for c in cells}) != 148:
        raise ValueError("Incomplete or duplicate manifest")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")}
    campaign = {
        "schema": "hebe.issue151-best148.v1",
        "cells": cells,
        "python": str(root / "env/bin/python"),
        "source_sha256": hashes,
        "config_sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("settings", "cells")
            for p in (root / folder).glob("*.json")
        },
        "runtime_path_file": str(
            next((root / "env/lib").glob("python*/site-packages"))
            / "frozen-experiment-dependencies.pth"
        ),
        "ale_data": "/data/release-user/hebe-ale-lite18.ktBuD5zt/data",
        "scope": (
            "108 math cells with 18 solves, 40 ALE cells with 30 solves. "
            "Best valid solution continuation. Historical Qwen proposer and solver. "
            "Pi 1.5.0; math 16 tools/18 turns; ALE 32 tools/33 turns. "
            "Output retries 10 extra, historical attempts preserved."
        ),
        "historical_hebe_wheel_sha256": hashlib.sha256(
            (old["apollo_pi"] / "alphahebe-0.2.0-py3-none-any.whl").read_bytes()
        ).hexdigest(),
    }
    write(root / "campaign.json", campaign)
    print(
        json.dumps(
            {
                "total": len(cells),
                "cohorts": {
                    f"{h}-{s}": sum(
                        c["row"]["harness"] == h and c["row"]["suite"] == s for c in cells
                    )
                    for h, s in itertools.product(old, tasks)
                },
            }
        )
    )


if __name__ == "__main__":
    main()
