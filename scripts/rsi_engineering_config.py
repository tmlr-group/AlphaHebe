"""Emit the engineering study recipe from frozen split IDs and deployment settings."""

import json
import os
import sys
from pathlib import Path

import yaml

benchmark = os.environ.get("BENCHMARK", "terminal_bench2")
if benchmark not in {"terminal_bench2", "swe_bench"}:
    raise ValueError("BENCHMARK must be terminal_bench2 or swe_bench")
method = os.environ.get("METHOD", "meta_harness")
if method not in {"none", "meta_harness", "tthe_frozen"}:
    raise ValueError("METHOD must be none, meta_harness or tthe_frozen")
ids = json.loads(Path(os.environ["SPLITS_JSON"]).read_text())
counts = (18, 18, 53) if benchmark == "terminal_bench2" else (32, 32, 236)
if set(ids) != {"train", "validation", "test"}:
    raise ValueError("SPLITS_JSON requires train, validation and test lists")
if any(len(ids[k]) != n for k, n in zip(("train", "validation", "test"), counts, strict=True)):
    raise ValueError(f"Expected split counts {counts}")
solver = os.environ.get("SOLVER_MODEL", "qwen3.8-27b-fp8")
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
        "harness": "terminus2" if benchmark == "terminal_bench2" else "mini_swe_agent",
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
    config.update(
        search={"iterations": 6},
        optimizer={"objective": "Improve reusable solver guidance from training traces."},
        internal_models={
            "proposer": {
                "kind": "codex",
                "model": "gpt-6.1-terra",
                "base_url": os.environ["PROPOSER_BASE_URL"],
                "api_key_env": "PROPOSER_API_KEY",
                "reasoning_effort": "medium",
                "context_window": 131072,
                "compact_at": 98304,
                "max_model_calls": 20,
                "output_tokens": 32768,
            }
        },
    )
yaml.safe_dump(config, stream=sys.stdout, sort_keys=False)
