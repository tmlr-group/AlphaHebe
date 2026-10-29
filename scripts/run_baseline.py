#!/usr/bin/env python
"""Run one frozen AlphaHebe improvement experiment arm end to end.

Example:
    python scripts/run_baseline.py \
        --harness pi \
        --model Qwen/Qwen3.6-35B-A3B \
        --algorithm grpo \
        --benchmark ale_bench \
        --config configs/baselines/pi_qwen_grpo_ale.yaml \
        --output runs/pi_qwen_grpo_ale

The configuration file owns every experimental decision; CLI selections only
override the four identity choices above. Credentials are referenced by
environment variable name and never appear in commands or persisted files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphahebe.experiments import load_spec, merge_cli, run_baseline
from alphahebe.experiments.config import read_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", choices=("pi", "deepseek_harness"))
    parser.add_argument("--model")
    parser.add_argument("--algorithm", choices=("none", "sft", "grpo", "gepa", "meta_harness"))
    parser.add_argument("--benchmark", choices=("hle_verified", "ale_bench", "evox_problems"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = read_yaml(args.config)
    overrides = {key: getattr(args, key) for key in ("harness", "model", "algorithm", "benchmark")}
    spec = load_spec(merge_cli(config, overrides), base_dir=args.config.resolve().parent)
    experiment = run_baseline(spec, args.output, resume=args.resume)
    print(json.dumps(experiment["result"], indent=2))
    print(
        json.dumps(
            {
                "spec_digest": experiment["spec_digest"],
                "report": str(Path(args.output).resolve() / "experiment.json"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
