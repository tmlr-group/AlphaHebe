"""Generate formal same-task Meta-Harness recipes for the existing task entries."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from skydiscover_catalog import benchmark_for_task

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
args = parser.parse_args()
math = args.task.startswith("math/")
task = args.task if math else os.environ.get("ALE_TASK", "ahc027")
if os.environ.get("PROPOSER_KIND", "codex") != "codex":
    raise ValueError(
        "Formal same-task launchers use Codex; use an explicit recipe for another proposer"
    )
seed = int(os.environ.get("SEED", "0"))
image = os.environ["PI_IMAGE"]
model = os.environ.get("MODEL", "qwen3.8-27b-fp8")
workspace = Path(os.environ["HARNESS_WORKSPACE"]).resolve()
if not workspace.exists():
    workspace.mkdir(parents=True)
    (workspace / "candidate.ts").write_text(
        'export default function (pi) { pi.on("session_start", async () => {}); }\n'
    )
    for command in (
        ["init", "-q"],
        ["add", "candidate.ts"],
        [
            "-c",
            "user.name=Hebe",
            "-c",
            "user.email=hebe@example.invalid",
            "commit",
            "-qm",
            "Initial Pi harness",
        ],
    ):
        subprocess.run(["git", "-C", str(workspace), *command], check=True)
if os.environ.get("SOLVER_CONFIG_JSON"):
    solver = json.loads(Path(os.environ["SOLVER_CONFIG_JSON"]).read_text())
else:
    if model != "qwen3.8-27b-fp8":
        raise ValueError("Set SOLVER_CONFIG_JSON to the selected model's qualified Pi profile")
    solver = {
        "context_window": 131072,
        "reasoning": "medium",
        "runtime_settings": {
            "context_window": 131072,
            "output_budget": "remaining_context",
            "reasoning": "medium",
            "sampling": {"temperature": 1, "top_p": 0.95, "top_k": 20, "seed": seed},
            "compaction": {"enabled": True, "reserve_tokens": 16384, "keep_recent_tokens": 20000},
            "transient_retries": 0,
        },
    }
if (
    solver.get("context_window") != 131072
    or solver.get("reasoning") != "medium"
    or solver.get("runtime_settings", {}).get("output_budget") != "remaining_context"
):
    raise ValueError(
        "The solver profile must bind medium reasoning and the 131072 remaining-context rule"
    )
# These are experiment controls, independent of the editable harness and model profile.
solver.update(
    runtime="podman",
    timeout=None,
    bash_timeout=600,
    max_tool_calls=16 if math else 32,
    max_turns=18 if math else 33,
)
if math:
    solver["max_turns"] = 18
benchmark_config = {}
if math:
    benchmark = benchmark_for_task(Path(os.environ["SKYDISCOVER_ROOT"]), task)
    benchmark_config = benchmark["config"]
    benchmark_config["problems"][0].update(mode="train")
    benchmark_config["hebe_evaluator_timeout"] = (
        600 if task.endswith("third_autocorr_ineq") else 360
    )
    configuration = {
        "benchmark_name": "evox_problems",
        "scorer_name": "evox_problems",
        "benchmark_config": benchmark_config,
    }
else:
    if len(task) != 6 or not task.startswith("ahc") or not task[3:].isdigit():
        raise ValueError("ALE_TASK must have the form ahcNNN")
    configuration = {
        "benchmark_name": "ale_bench",
        "scorer_name": "ale_bench",
        "benchmark_config": {
            "problem_ids": [task],
            "lite_version": False,
            "code_language": "cpp20",
            "judge_version": "202301",
            "execution_profile": "docker",
        },
        "scorer_config": {
            "evaluation_mode": "private",
            "submission_source": "workspace",
            "record_case_results": True,
            "public_num_seeds": 50,
            "execution_profile": "docker",
            "num_workers": 8,
        },
        "ale_feedback": {"rounds": 3, "parallel_judges": 8},
    }
configuration.update(num_samples=1, task_retries=0, max_concurrent=1)
measurement = {
    "search_only": True,
    "search": {"configuration": configuration, "timeout_seconds": None},
}
if math:
    measurement["solution_rounds"] = 10
recipe = {
    "schema": "alphahebe.baseline-unified.v1",
    "method": "meta_harness",
    "mode": "optimization",
    "target": {
        "harness": "pi",
        "version": "1.5.0",
        "runtime": "podman",
        "image": image,
        "model": {
            "name": model,
            "api_base": os.environ["OPENAI_BASE_URL"],
            "api_key_env": "OPENAI_API_KEY",
        },
        "config": solver,
    },
    "artifact": {
        "kind": "source",
        "source": {"workspace": str(workspace), "entrypoint": "candidate.ts"},
    },
    "internal_models": {
        "proposer": {
            "kind": "codex",
            "model": "gpt-6.1-terra",
            "base_url": os.environ["PROPOSER_BASE_URL"],
            "api_key_env": "PROPOSER_API_KEY",
            "reasoning_effort": "medium",
            "max_model_calls": 20,
            "output_tokens": 32768,
        }
    },
    "optimizer": {"objective": "Improve the harness using only same-task public solver history."},
    "search": {"iterations": 9, "max_trials": 10},
    "measurement": measurement,
}
yaml.safe_dump(recipe, sys.stdout, sort_keys=False)
