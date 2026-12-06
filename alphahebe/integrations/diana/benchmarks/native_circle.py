"""Bind native Circle Packing receipts to the same original mathematical verifier.

Search and promotion are separate execution authorities, not held-out task data.
The recipe measures candidate validity and selection, never generalization.
"""

from __future__ import annotations

import hashlib
import json

REVISION = "0d932b690670a7e544388ad362e9876c8bd256a0"
TASK = "circle_packing_square"


def validate_envelopes(search, promotion):
    from alphadiana.benchmarks.skydiscover.benchmark import EvoXNativeBenchmark

    tasks = []
    for authority, config in (("search", search), ("promotion", promotion)):
        if (
            config.get("benchmark_name") != "evox_native"
            or config.get("scorer_name") != "evox_native"
        ):
            raise ValueError("Native Circle Packing requires the original evox_native scorer")
        settings = config.get("benchmark_config", {})
        if (
            set(settings) != {"catalog", "task_id", "authority"}
            or settings["task_id"] != TASK
            or settings["authority"] != authority
        ):
            raise ValueError(
                "Native Circle Packing requires an explicit catalog and matching authority"
            )
        (task,) = EvoXNativeBenchmark().load_tasks(settings)
        binding = task.metadata["native_task"]
        if binding["source_revision"] != REVISION:
            raise ValueError("Native Circle Packing requires the pinned SkyDiscover revision")
        tasks.append(task)
    bindings = [
        {key: value for key, value in task.metadata["native_task"].items() if key != "authority"}
        for task in tasks
    ]
    if bindings[0] != bindings[1] or search.get("scorer_config") != promotion.get("scorer_config"):
        raise ValueError(
            "Native search and promotion must bind the same task, verifier and runtime"
        )
    return tasks


def preflight(search, promotion):
    from alphadiana.benchmarks.skydiscover.scorer import EvoXNativeScorer

    from alphahebe.integrations.diana.runtime.provenance import verify_runtime

    verify_runtime()
    tasks = validate_envelopes(search, promotion)
    scorer = EvoXNativeScorer()
    try:
        scorer.setup(search["scorer_config"])
        for task in tasks:
            scorer.validate_task(task)
        runtime = json.dumps(scorer.runtime_identity, sort_keys=True, separators=(",", ":"))
        return {
            "task": TASK,
            "backend": "evox_native",
            "source_revision": REVISION,
            "runtime_sha256": hashlib.sha256(runtime.encode()).hexdigest(),
            "evaluator_sha256": tasks[0].metadata["native_task"]["evaluator_sha256"],
            "scope": "Original mathematical verifier; promotion is not held-out task data",
        }
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Native Circle Packing runtime unavailable: {error}") from error
    finally:
        scorer.teardown()
