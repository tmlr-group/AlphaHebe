"""Generate formal same-task Meta-Harness recipes for the existing task entries."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from proposer_config import proposer_config
from skydiscover_catalog import benchmark_for_task

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
args = parser.parse_args()
math = args.task.startswith("math/")
task = args.task if math else os.environ.get("ALE_TASK", "ahc027")
seed = int(os.environ.get("SEED", "0"))
image = os.environ["PI_IMAGE"]
model = os.environ.get("MODEL", "qwen3.8-27b-fp8")
workspace = Path(os.environ["HARNESS_WORKSPACE"]).resolve()
legacy_scope = os.environ.get("HARNESS_EDIT_SCOPE")
if legacy_scope is not None and legacy_scope not in {"entrypoint", "full_harness"}:
    raise ValueError("HARNESS_EDIT_SCOPE must be entrypoint or full_harness")
edit_route = os.environ.get(
    "HARNESS_EDIT_ROUTE", "candidate_ts" if legacy_scope == "entrypoint" else "vanilla"
)
if edit_route not in {"vanilla", "candidate_ts"}:
    raise ValueError("HARNESS_EDIT_ROUTE must be vanilla or candidate_ts")
edit_scope = "full_harness" if edit_route == "vanilla" else "entrypoint"
if legacy_scope is not None and legacy_scope != edit_scope:
    raise ValueError("HARNESS_EDIT_ROUTE conflicts with HARNESS_EDIT_SCOPE")
entrypoint = "harness.json" if edit_scope == "full_harness" else "candidate.ts"
if not workspace.exists():
    workspace.mkdir(parents=True)
    if edit_scope == "full_harness":
        (workspace / "harness.json").write_text(
            json.dumps(
                {
                    "schema": "diana.pi-harness-bundle.v1",
                    "extension": "extension.ts",
                    "system_prompt": "system.md",
                    "system_prompt_mode": "append",
                    "pi_overrides": {},
                },
                indent=2,
            )
            + "\n"
        )
        (workspace / "system.md").write_text("")
        (workspace / "extension.ts").write_text("export default function (pi) {}\n")
    else:
        (workspace / "candidate.ts").write_text(
            'export default function (pi) { pi.on("session_start", async () => {}); }\n'
        )
    for command in (
        ["init", "-q"],
        ["add", "."],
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
if not (workspace / entrypoint).is_file():
    raise ValueError(
        "Prepare a fresh harness workspace for the selected edit scope; do not migrate a live run"
    )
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
    network_isolation=True,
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
        "edit_route": "vanilla" if edit_scope == "full_harness" else "candidate_ts",
        "edit_scope": "harness",
        "source": {"workspace": str(workspace), "entrypoint": entrypoint, "edit_scope": edit_scope},
    },
    "internal_models": {"proposer": proposer_config()},
    "optimizer": {"objective": "Improve the harness using only same-task public solver history."},
    "search": {"iterations": 9, "max_trials": 10},
    "measurement": measurement,
}
yaml.safe_dump(recipe, sys.stdout, sort_keys=False)
