"""Evaluate native agents on the first two tasks of a pinned local AIME snapshot.

Pass a directory containing the original benchmark parquet file. The output is
private evaluator evidence. This bounded smoke checks execution and scoring, not
statistical model quality; incorrect answers are reported separately from errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope


def run(args):
    if not math.isfinite(args.task_timeout) or args.task_timeout <= 0:
        raise ValueError("task_timeout must be positive and finite")
    dataset = args.dataset.resolve()
    files = sorted(dataset.glob("*.parquet"))
    if not files:
        raise ValueError("Dataset directory must contain the pinned benchmark parquet")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    snapshot = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "aime",
            "scorer_name": "numeric",
            "benchmark_config": {"dataset": str(dataset), "dataset_indices": [0, 1]},
            "max_concurrent": 1,
            "task_retries": 0,
        },
        timeout_seconds=2 * args.task_timeout + 60,
        credential_env={"api_key": args.credential_env},
    )
    agent = {
        "name": args.agent,
        "version": args.model,
        "config": {
            "image": args.image,
            "api_base": args.api_base,
            "model": args.model,
            "timeout": args.task_timeout,
            "max_tokens": 8192,
            "system_prompt": (
                "Solve the mathematics problem carefully. The workspace is /work. "
                "Use the available shell or Python tools to verify calculations. "
                "End with the final integer answer in \\boxed{}."
            ),
        },
    }
    executor = DianaExecutor(output / "private", envelope)
    evidence = executor.execute(DianaAgentConfigCodec().dump(agent), candidate_id="aime-smoke")
    if snapshot != {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}:
        raise RuntimeError("Benchmark snapshot changed during evaluation")
    summary = {
        "agent": args.agent,
        "model": args.model,
        "image": args.image,
        "dataset_files_sha256": snapshot,
        "dataset_indices": [0, 1],
        "executor_identity": executor.identity,
        "evidence": asdict(evidence),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    if evidence.status != "complete" or len(evidence.rewards) != 2:
        raise RuntimeError("Smoke requires two completed, validly scored benchmark tasks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("pi", "deepseek_harness"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--credential-env", required=True)
    parser.add_argument("--task-timeout", type=float, default=300)
    run(parser.parse_args())
