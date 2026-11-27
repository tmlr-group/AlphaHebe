"""Bounded real-model GSM8K smoke for GEPA or basic Meta-Harness.

Uses two official training rows and two official test rows, pinned by upstream
commit and complete-file hashes. This validates runtime behavior, not benchmark
quality. All calls use the supplied live endpoints; no model fixture is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.optimization.optimize import run

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
HASHES = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
BASELINE = """export default function(pi) {
  pi.on("before_agent_start", async (event) => ({
    systemPrompt: event.systemPrompt + "\\nSolve the problem carefully."
  }));
}
"""


def tasks(cache: Path, split: str):
    path = cache / f"gsm8k-{split}.jsonl"
    url = (
        "https://raw.githubusercontent.com/openai/grade-school-math/"
        f"{REVISION}/grade_school_math/data/{split}.jsonl"
    )
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[split]:
        raise ValueError(f"GSM8K {split} source hash differs from the pinned dataset")
    rows = [json.loads(line) for line in path.read_text().splitlines()[:2]]
    return [
        {
            "id": f"gsm8k-{split}-{i}",
            "problem": row["question"],
            "answer": row["answer"].rsplit("#### ", 1)[1].replace(",", "").strip(),
        }
        for i, row in enumerate(rows)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gepa", "meta_harness"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-cache", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--solver-base-url", required=True)
    parser.add_argument("--solver-model", required=True)
    parser.add_argument("--solver-key-env", required=True)
    parser.add_argument("--proposer-base-url", required=True)
    parser.add_argument("--proposer-model", required=True)
    parser.add_argument("--proposer-key-env", required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    args.dataset_cache.mkdir(parents=True, exist_ok=True)
    training, heldout = (tasks(args.dataset_cache, split) for split in ("train", "test"))
    agent = {
        "name": "pi",
        "version": "gsm8k-smoke-v1",
        "config": {
            "image": args.image,
            "api_base": args.solver_base_url,
            "model": args.solver_model,
            "timeout": 180,
            "max_tokens": 2048,
            "system_prompt": "Solve the math problem. Use bash to check arithmetic. "
            "Return only the final numeric answer, without explanation.",
        },
    }

    def envelope(rows):
        return {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "task_retries": 0,
                "benchmark_config": {"problems": rows},
            },
            "timeout_seconds": 600,
            "credential_env": {"api_key": args.solver_key_env},
        }

    config = {
        "method": args.method,
        "artifact": {"kind": "configuration", "agent": agent},
        "search": envelope(training),
        "promotion": envelope(heldout),
        "max_trials": 6 if args.method == "gepa" else 2,
    }
    model = {
        "base_url": args.proposer_base_url,
        "model": args.proposer_model,
        "api_key_env": args.proposer_key_env,
    }
    source = output / "baseline-source"
    if args.method == "gepa":
        config["optimizer"] = {
            "steps": 1,
            "budget": {
                "task_calls": 6,
                "verify_calls": 6,
                "reflection_calls": 2,
                "wall_time_s": 1200,
                "max_tokens": 2048,
            },
            "reflection": {**model, "max_tokens": 2048, "request_timeout_s": 180},
            "engine": {"objective": "Improve general math problem solving and answer formatting."},
        }
    else:
        source.mkdir()
        (source / "candidate.ts").write_text(BASELINE)
        for command in (
            ["init", "--quiet"],
            ["add", "candidate.ts"],
            [
                "-c",
                "user.name=Smoke",
                "-c",
                "user.email=smoke@example.invalid",
                "commit",
                "--quiet",
                "-m",
                "Pi math baseline",
            ],
        ):
            subprocess.run(["git", "-C", str(source), *command], check=True)
        config["artifact"] = {
            "kind": "source",
            "workspace": str(source),
            "revision": subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
            ).strip(),
            "entrypoint": "candidate.ts",
            "agent": agent,
        }
        config["optimizer"] = {
            "iterations": 1,
            "objective": "Improve the Pi extension's general math problem-solving guidance "
            "using the before_agent_start event and its systemPrompt return field. "
            "Keep runtime/model/tool bindings unchanged. Only candidate.ts may change. "
            "Do not embed particular benchmark questions or answers in the extension.",
            "proposer": {**model, "timeout_seconds": 300},
        }
    write_json(output / "config.json", config)
    write_json(
        output / "dataset.json",
        {
            "repository": "openai/grade-school-math",
            "commit": REVISION,
            "sha256": HASHES,
            "rows": {"train": [0, 1], "test": [0, 1]},
        },
    )
    result = run(config, output / "run")
    if source.exists():
        shutil.rmtree(source)
    # A complete resume must not change any durable call journal or result.
    journal_paths = sorted((output / "run/private").glob("*-calls.json"))
    before = {str(p): p.read_bytes() for p in journal_paths}
    resumed = run(config, output / "run", resume=True)
    if resumed != result or any(p.read_bytes() != before[str(p)] for p in journal_paths):
        raise RuntimeError("Completed-run resume changed its result or call journal")
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphahebe.integrations.diana.runtime.replay",
            str(output / "run/history"),
            result["selected_execution"],
            str(output / "run/private/promotion.json"),
            "--output",
            str(output / "replay"),
            "--key",
            "gsm8k-selected",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if replay.returncode:
        raise RuntimeError("Replay failed; inspect the private run evidence")
    replay_result = json.loads(replay.stdout)
    if replay_result["status"] != "complete":
        raise RuntimeError("Replay did not complete")
    resumed_after_replay = run(config, output / "run", resume=True)
    if resumed_after_replay != result or any(
        p.read_bytes() != before[str(p)] for p in journal_paths
    ):
        raise RuntimeError("Resume after replay changed its result or call journal")
    records = []
    for path in sorted((output / "run/private").glob("*/**/result.json")):
        value = json.loads(path.read_text())
        expected_ids = {row["id"] for row in (training if "search" in path.parts else heldout)}
        if {row["task_id"] for row in value["records"]} != expected_ids or len(
            value["records"]
        ) != 2:
            raise RuntimeError("Benchmark task coverage differs from the frozen split")
        for record in value["records"]:
            if record.get("error") or record.get("score") is None:
                raise RuntimeError("Benchmark produced an invalid evaluation")
            records.append({"task": record["task_id"], "score": record["score"]})
    if not records:
        raise RuntimeError("Benchmark produced no scored records")
    write_json(
        output / "smoke.json",
        {
            "result": result,
            "replay": replay_result,
            "scored_records": records,
            "resume_unchanged": True,
            "resume_after_replay_unchanged": True,
        },
    )
    print(
        json.dumps(
            {
                "result": result,
                "records": len(records),
                "replay": "complete",
                "resume": "unchanged",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
