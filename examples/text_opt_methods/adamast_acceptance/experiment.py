"""Run the frozen Diana Pi comparison for Hebe #34."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.adamast.backend import AdaMastBackendConfig, AdaMastDiagnosisBackend
from alphahebe.integrations.diana.optimization.diagnosis import diagnostic_traces
from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope

from .tasks import CONTRACT, build_splits

MODEL = "qwen3.8-27b-fp8"
MODEL_REVISION = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
IMAGE = "sha256:32f520010ac9aeed49607d18495477cc79ec0e4bd096fd146f7381cc230159a0"
MODEL_PORT = int(os.environ.get("HEBE_ACCEPTANCE_MODEL_PORT", "18950"))
MODEL_URL = f"http://host.containers.internal:{MODEL_PORT}/v1"
OPTIMIZER_URL = f"http://127.0.0.1:{MODEL_PORT}/v1"
SEEDS = (0, 17)
ARMS = ("score-only", "diagnosis-guided")
JUDGE = {"provider": "openai", "model": MODEL, "max_trace_chars": 18000, "max_output_tokens": 2048}
BASELINE = {
    "name": "pi",
    "version": "mac-qwen-fp8",
    "config": {
        "runtime": "podman",
        "image": IMAGE,
        "model": MODEL,
        "api_base": MODEL_URL,
        "timeout": 120,
        "max_tokens": 1536,
        "max_turns": 4,
        "context_window": 16384,
        "system_prompt": "Solve the task. Return only the requested single integer.",
    },
}


def envelope(cases, *, protected=False):
    return {
        "configuration": {
            "benchmark_name": "custom",
            "benchmark_config": {
                "problems": [
                    {
                        "id": case.task_id,
                        "problem": case.task.removesuffix(CONTRACT) + " Return only the integer.",
                        "answer": str(case.answer),
                        **(
                            {"metadata": {"private": f"protected-metadata-{case.task_id}"}}
                            if protected
                            else {}
                        ),
                    }
                    for case in cases
                ]
            },
            "scorer_name": "numeric",
            "scorer_config": {"tolerance": 0.0},
            "max_concurrent": 1,
            "task_retries": 0,
        },
        "timeout_seconds": 900,
        "credential_env": {"api_key": "DIANA_LOCAL_API_KEY"},
    }


def evaluate(directory, agent, cases, label):
    directory.mkdir(mode=0o700)
    executor = DianaExecutor(directory, EvaluationEnvelope(**envelope(cases)))
    evidence = executor.execute(DianaAgentConfigCodec().dump(agent), candidate_id=label)
    write_json(directory / "evidence.json", asdict(evidence))
    results = list(directory.glob("*/result.json"))
    if len(results) != 1:
        raise RuntimeError(f"{label}: no unique Diana result, see {directory}")
    return json.loads(results[0].read_text())["records"]


def discover(output, splits):
    evaluate(output / "discovery", BASELINE, splits["discovery"], "discovery")
    export_discovery(output, splits)


def export_discovery(output, splits):
    results = list((output / "discovery").glob("*/result.json"))
    if len(results) != 1:
        raise RuntimeError("Expected one discovery result")
    rows = json.loads(results[0].read_text())["records"]
    usable = [row for row in rows if row.get("trajectory")]
    write_json(
        output / "discovery-coverage.json",
        {"included": [row["task_id"] for row in usable], "expected": len(splits["discovery"])},
    )
    traces = diagnostic_traces(usable, "discovery")
    with (output / "discovery-traces.jsonl").open("x") as stream:
        for trace in traces:
            stream.write(json.dumps(trace.to_adamast_record(), ensure_ascii=False) + "\n")


def recipe(seed, arm, splits):
    options = {
        "feedback": "score_only",
        "steps": 1,
        "budget": {
            "seed": seed,
            "task_calls": 4,
            "verify_calls": 4,
            "reflection_calls": 1,
            "wall_time_s": 1800,
        },
        "reflection": {"base_url": OPTIMIZER_URL, "model": MODEL, "max_tokens": 1536},
    }
    if arm == "diagnosis-guided":
        options["diagnosis"] = JUDGE
    return {
        "run_id": f"{arm}-{seed}",
        "method": "gepa",
        "artifact": {"kind": "configuration", "agent": BASELINE},
        "search": envelope(splits["search"]),
        "promotion": envelope(splits["promotion"], protected=True),
        "optimizer": options,
        "max_trials": 4,
    }


def compare(output, splits):
    for seed in SEEDS:
        for arm in ARMS:
            print(f"search and promotion: {arm}/{seed}", flush=True)
            config = recipe(seed, arm, splits)
            write_json(output / f"{arm}-{seed}.json", config)
            try:
                run(config, output / config["run_id"])
            except Exception as exc:
                write_json(
                    output / f"{config['run_id']}-failure.json",
                    {"type": type(exc).__name__, "error": str(exc)},
                )
                print(f"{config['run_id']} failed: {exc}", flush=True)


def heldout(output, splits):
    for seed in SEEDS:
        candidates = {"incumbent": BASELINE}
        for arm in ARMS:
            path = output / f"{arm}-{seed}" / "selected/payload.bin"
            if path.is_file():
                candidates[arm] = json.loads(path.read_bytes())
        for arm, agent in candidates.items():
            label = f"{arm}-{seed}"
            print(f"held-out: {label}", flush=True)
            rows = evaluate(output / f"heldout-{label}", agent, splits["heldout"], label)
            usable = [row for row in rows if row.get("trajectory")]
            write_json(
                output / f"heldout-public-{label}.json",
                [
                    {"task_id": row["task_id"], "trace": trace.to_adamast_record()}
                    for row in usable
                    for trace in diagnostic_traces([row], label)
                ],
            )


def audit(output):
    from alphahebe.optimization.evidence import DiagnosticTrace

    backend = AdaMastDiagnosisBackend(
        output / "heldout-diagnosis", AdaMastBackendConfig(enabled=True, freeze=True, **JUDGE)
    )
    # Freeze the sample rule independently of diagnosis or score outcomes.
    # Audit the first case of each family in both selected arms of both seeds.
    for seed in SEEDS:
        for arm in ARMS:
            label = f"{arm}-{seed}"
            path = output / f"heldout-public-{label}.json"
            if not path.is_file():
                continue
            records = json.loads(path.read_text())
            audit_ids = {case.task_id for case in build_splits()["heldout"][::3]}
            traces = tuple(
                DiagnosticTrace(**record["trace"])
                for record in records
                if record["task_id"] in audit_ids
            )
            if not traces:
                continue
            for repeat in (1, 2):
                print(f"blind audit: {label}/{repeat}", flush=True)
                backend.run_iteration(f"{label}-{repeat}", traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("discover", "export-discovery", "compare", "heldout", "audit")
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    splits = build_splits()
    if args.stage == "discover":
        args.output.mkdir(mode=0o700)
        write_json(
            args.output / "protocol.json",
            {
                "source": "Apollo #441 ceaba3811afbd49fa8bb0a7b435594536103e41b",
                "model_revision": MODEL_REVISION,
                "model_serving": os.environ.get("HEBE_ACCEPTANCE_MODEL_SERVING", "oMLX direct"),
                "recipes": [recipe(seed, arm, splits) for seed in SEEDS for arm in ARMS],
                "splits": {key: [asdict(case) for case in cases] for key, cases in splits.items()},
                "split_sha256": digest(
                    {key: [asdict(case) for case in cases] for key, cases in splits.items()}
                ),
                "primary_taxonomy": "AdaMAST 0.2.2.2 built-in frozen MAST",
                "generated_taxonomy": "separate discovery agreement stage; no automatic admission",
                "audit_sample": "first held-out case per family in each selected arm and seed",
                "audit_repeats": 2,
                "model_seeding": "GEPA seeds 0 and 17; serving parameters recorded separately",
                "candidate_budget": "one reflection and at most four search evaluations per arm",
            },
        )
    protocol = json.loads((args.output / "protocol.json").read_text())
    if (
        digest({key: [asdict(case) for case in cases] for key, cases in splits.items()})
        != protocol["split_sha256"]
    ):
        raise ValueError("Frozen task split changed")
    if [recipe(seed, arm, splits) for seed in SEEDS for arm in ARMS] != protocol["recipes"]:
        raise ValueError("Frozen optimization recipe changed")
    if args.stage == "export-discovery":
        export_discovery(args.output, splits)
    elif args.stage == "audit":
        audit(args.output)
    else:
        {"discover": discover, "compare": compare, "heldout": heldout}[args.stage](
            args.output, splits
        )


if __name__ == "__main__":
    main()
