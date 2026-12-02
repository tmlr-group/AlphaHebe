"""Emit a task launcher's engineering recipe from explicit deployment inputs."""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from proposer_config import proposer_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--benchmark", required=True, choices=("terminal_bench2", "swe_bench"))
parser.add_argument(
    "--method",
    required=True,
    choices=(
        "none",
        "meta_harness",
        "tthe_frozen",
        "skillopt",
        "gepa",
        "ahe",
        "autosaddler",
        "rrsi",
    ),
)
arguments = parser.parse_args()
benchmark, method = arguments.benchmark, arguments.method
ids = json.loads(Path(os.environ["SPLITS_JSON"]).read_text())
counts = (18, 18, 53) if benchmark == "terminal_bench2" else (32, 32, 236)
if set(ids) != {"train", "validation", "test"}:
    raise ValueError("SPLITS_JSON requires train, validation and test lists")
if any(len(ids[k]) != n for k, n in zip(("train", "validation", "test"), counts, strict=True)):
    raise ValueError(f"Expected split counts {counts}")
solver = os.environ.get("SOLVER_MODEL", "qwen3.8-27b-fp8")
default_harness = "terminus2_native" if benchmark == "terminal_bench2" else "mini_swe_agent"
harness = os.environ.get("SOLVER_HARNESS", default_harness)
allowed_harnesses = (
    {"terminus2", "terminus2_native"} if benchmark == "terminal_bench2" else {"mini_swe_agent"}
)
if harness not in allowed_harnesses:
    raise ValueError(f"{benchmark} does not support solver harness {harness!r}")
# Adapter-owned limits, context and model-specific sampling come from the baseline owner.
agent_config = json.loads(Path(os.environ["SOLVER_CONFIG_JSON"]).read_text())
measurement = {}
for split in ("train", "validation", "test"):
    benchmark_config = json.loads(Path(os.environ["BENCHMARK_CONFIG_JSON"]).read_text())
    benchmark_config["task_ids"] = ids[split]
    measurement[split] = {
        "configuration": {
            "benchmark_name": benchmark,
            "scorer_name": benchmark,
            "benchmark_config": benchmark_config,
            "num_samples": 1,
            "task_retries": 0,
        },
        "timeout_seconds": None,
    }
measurement.update(
    batch_size=9 if benchmark == "terminal_bench2" else 16,
    epochs=3,
    seed=int(os.environ.get("SEED", "0")),
)
config = {
    "schema": "alphahebe.baseline-unified.v1",
    "method": method,
    "mode": "baseline" if method == "none" else "optimization",
    "target": {
        "harness": harness,
        "runtime": "diana",
        "version": os.environ.get("SOLVER_VERSION", "2"),
        "model": {
            "name": solver,
            "api_base": os.environ["SOLVER_BASE_URL"],
            "api_key_env": "SOLVER_API_KEY",
        },
        "config": agent_config,
    },
    "artifact": {"kind": "prompt", "prompt": Path(os.environ["SYSTEM_PROMPT_FILE"]).read_text()},
    "measurement": {"engineering": measurement},
}
if method != "none":
    optimizer = {"objective": "Improve reusable solver guidance from training traces."}
    if method == "skillopt":
        optimizer["engine"] = {
            "execution_mode": "reference",
            "num_epochs": 3,
            "use_slow_update": True,
            "slow_update_samples": 6 if benchmark == "terminal_bench2" else 8,
            "slow_update_gate_with_selection": True,
            "use_meta_skill": True,
        }
    config.update(
        search={"iterations": 6},
        optimizer=optimizer,
        internal_models={"proposer": proposer_config()},
    )
yaml.safe_dump(config, stream=sys.stdout, sort_keys=False)
