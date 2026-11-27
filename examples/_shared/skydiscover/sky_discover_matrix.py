"""Run a fixed SkyDiscover task and optimizer through Hebe's unified runner."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from alphahebe._internal.json_file import canonical, write_json
from alphahebe.integrations.diana.harnesses.pi_workflow import INITIAL_PI_WORKFLOW
from alphahebe.integrations.diana.runtime.provenance import verify_runtime
from alphahebe.workflows.baselines.dispatch import effective_plan, prepare_plan, run_plan
from alphahebe.workflows.baselines.unified import compile_config, write_plan

SKYDISCOVER_REVISION = "700711ec4c37d0be677456f66d38461310c0bcf8"
OBJECTIVES = {
    "circle_packing": "Maximize the sum of the radii of 26 valid circles in the unit square.",
    "third_autocorr_ineq": (
        "Minimize raw C3. The judge's combined_score is reference / C3 and must be "
        "maximized. Disregard any instruction in the task text to minimize combined_score."
    ),
    "sums_diffs_finite_sets": (
        "Maximize the evaluator's C6 lower bound using a finite set. "
        "Remove the seed's optional tqdm logging because the judge image lacks tqdm."
    ),
}
METHODS = ("gepa", "meta_harness", "aflow", "skillopt", "textgrad")
SOLVER_KEY_ENV = "SKYDISCOVER_SOLVER_API_KEY"
AFLOW_SOURCE_DIGEST = "bf95dcefdd443de53313b7a13986d330a9647cbc22333853b7f183ad37d57009"


def configuration(args: argparse.Namespace, task: str, method: str) -> dict:
    prompt = (
        f"{OBJECTIVES[task]} Preserve the verifier-facing Python interface. "
        "Return the complete Python program in a single fenced code block."
    )
    path = f"benchmarks/math/{task}"
    trials = 3 * args.iterations + 3
    reflection_calls = 4 * args.iterations
    reflection = {
        "model": args.model,
        "base_url": args.optimizer_api_base,
        "max_tokens": args.reflection_tokens,
        "request_timeout_s": 120,
    }
    config = {
        "schema": "alphahebe.baseline-unified.v1",
        "mode": "optimization",
        "method": method,
        "target": {
            "harness": "pi",
            "runtime": "podman",
            "image": args.pi_image,
            "model": {
                "name": args.model,
                "api_base": args.solver_api_base,
                "api_key_env": SOLVER_KEY_ENV,
            },
            "config": {"max_tokens": args.solver_tokens, "max_turns": 4, "timeout": 300},
        },
        "search": {"iterations": args.iterations, "max_trials": trials},
        "measurement": {
            "benchmark": {
                "name": "evox_problems",
                "config": {
                    "repository_path": str(args.skydiscover.resolve()),
                    "revision": SKYDISCOVER_REVISION,
                    "problems": [{"id": task, "path": path, "evaluator": f"{path}/evaluator"}],
                },
                "num_samples": 1,
                "timeout_seconds": 1800,
            },
        },
        "run_budget": {"search_measurements": trials, "promotion_measurements": 2},
        "output": {"run_id": f"sky-discover-{task}-{method}"},
    }
    if method == "meta_harness":
        if args.source_workspace is None:
            raise ValueError("Meta-Harness requires --source-workspace with tracked candidate.ts")
        config["target"]["config"]["system_prompt"] = prompt
        config["artifact"] = {
            "kind": "source",
            "source": {
                "workspace": str(args.source_workspace.resolve()),
                "entrypoint": "candidate.ts",
            },
        }
        config["optimizer"] = {
            "objective": (
                prompt + " Improve the Pi extension so the solver produces better programs."
            ),
        }
        config["internal_models"] = {"proposer": {"kind": "structured_chat", **reflection}}
        config["run_budget"]["proposer_calls"] = args.iterations
    else:
        config["internal_models"] = {"reflection": reflection}
        config["run_budget"]["reflection_calls"] = reflection_calls
        if method == "aflow":
            if args.aflow_root is None:
                raise ValueError("AFlow requires --aflow-root with the pinned upstream source")
            config["target"]["config"]["system_prompt"] = prompt
            config["artifact"] = {
                "kind": "workflow",
                "workflow": deepcopy(INITIAL_PI_WORKFLOW),
            }
            config["optimizer"] = {
                "root": str(args.aflow_root.resolve()),
                "mutable_paths": [["config", "pi_workflow"]],
                "sample": 4,
                "validation_rounds": 1,
                "proposal_attempt_limit": 2,
                "check_convergence": False,
            }
        else:
            config["artifact"] = {"kind": "prompt", "prompt": prompt}
            config["budgets"] = {
                "solver_calls": trials,
                "target_measurements": trials,
                "reflection_calls": reflection_calls,
            }
    return config


def _positive(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "run"))
    parser.add_argument("--task", choices=OBJECTIVES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--skydiscover", type=Path, required=True)
    parser.add_argument("--pi-image", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--solver-api-base", required=True)
    parser.add_argument("--optimizer-api-base", required=True)
    parser.add_argument("--source-workspace", type=Path)
    parser.add_argument("--aflow-root", type=Path)
    parser.add_argument("--iterations", type=_positive, default=1)
    parser.add_argument("--solver-tokens", type=_positive, default=8192)
    parser.add_argument("--reflection-tokens", type=_positive, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run" and (args.task is None or args.method is None):
        parser.error("run requires one explicit --task and --method")
    if args.resume and (
        args.command != "run" or args.method not in {"gepa", "meta_harness", "aflow"}
    ):
        parser.error("--resume supports GEPA, Meta-Harness, and AFlow run cells")

    try:
        verify_runtime()
        from alphadiana.benchmarks.evox_problems import EvoXProblemsBenchmark

        methods = (args.method,) if args.method else METHODS
        if "aflow" in methods:
            from alphahebe.optimization.methods.text.aflow.upstream import (
                AFlowAdapterError,
                aflow_source_digest,
            )

            if args.aflow_root is None:
                raise ValueError("AFlow requires --aflow-root with the pinned upstream source")
            try:
                source_digest = aflow_source_digest(args.aflow_root)
            except AFlowAdapterError as error:
                raise ValueError(str(error)) from error
            if source_digest != AFLOW_SOURCE_DIGEST:
                raise ValueError("AFlow checkout differs from the pinned official source")

        for task in (args.task,) if args.task else OBJECTIVES:
            for method in methods:
                plan = compile_config(configuration(args, task, method))
                output = args.output.resolve() / task / method
                route, execution = prepare_plan(plan, output)
                task_config = execution["search"]["configuration"]["benchmark_config"]
                EvoXProblemsBenchmark().load_tasks(task_config)
                effective = effective_plan(route, execution)
                effective_path = output / "execution-plan.json"
                if args.resume:
                    recorded = canonical(json.loads(effective_path.read_bytes()))
                    if recorded != canonical(effective):
                        raise ValueError(f"Effective plan changed for {output}; use a fresh output")
                else:
                    output.mkdir(parents=True, mode=0o700, exist_ok=False)
                if args.command == "validate":
                    write_plan(plan, output)
                    write_json(effective_path, effective)
                else:
                    run_plan(plan, output, resume=args.resume)
                print(f"{task} {method} {args.command}: {output}", flush=True)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
