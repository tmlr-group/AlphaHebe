"""Measure one matched ALE candidate and store its private audit separately."""

from pathlib import Path

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.benchmarks.ale_bench import _finite, _verdict, public_rounds


def _private_audit(record, public, *, task_id):
    selected = public["selected_round"]
    digest = public["rounds"][selected - 1]["source_sha256"] if selected else None
    audit = {"task_id": task_id, "selected_round": selected, "source_sha256": digest}
    if selected is None:
        return {**audit, "status": "not_applicable"}
    scored = record.get("score_metadata", {})
    if record.get("error") or not scored:
        return {**audit, "status": "failed", "reason": "private_result_unavailable"}
    if not isinstance(scored, dict):
        return {**audit, "status": "failed", "reason": "invalid_private_result"}
    if scored.get("source_sha256") != digest:
        return {**audit, "status": "failed", "reason": "source_mismatch"}
    verdict = scored.get("judge_result")
    count = scored.get("private_case_count")
    if (
        scored.get("evaluation_mode") != "private"
        or scored.get("submission_source") != "workspace"
        or not _verdict(verdict)
        or verdict == "INTERNAL_ERROR"
        or not _finite(scored.get("absolute_score"))
        or type(count) is not int
        or count < 1
        or scored.get("reported_case_count") != count
    ):
        return {**audit, "status": "failed", "reason": "invalid_private_result"}
    aggregate = {"verdict": verdict, "reported_cases": count}
    aggregate.update(
        (name, scored[name])
        for name in ("absolute_score", "relative_score", "performance", "rank")
        if _finite(scored.get(name))
    )
    return {**audit, "status": "completed", "aggregate": aggregate}


def measure_harness(config, *, audit_path: Path | None = None):
    """Run fresh native Pi; return only public evidence, optionally write a private audit."""

    from alphahebe.integrations.diana.runtime.provenance import verify_runtime

    verify_runtime()
    from alphadiana.workflows.runner import Runner

    if (
        config.agent_name != "pi"
        or config.benchmark_name != "ale_bench"
        or config.ale_feedback is None
        or config.redo_all
        or config.num_samples != 1
        or len(config.benchmark_config.get("problem_ids", [])) != 1
    ):
        raise ValueError("Expected one fresh native Pi ALE feedback run for one task")
    destination = Path(config.output_dir)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    runner = Runner(config)
    try:
        runner.setup()
        runner.run()
        (row,) = runner.result_store.load()
        task_id = config.benchmark_config["problem_ids"][0]
        if row["task_id"] != f"ale_bench_{task_id}" or row["sample_index"] != 0:
            raise ValueError("Unexpected Diana task or sample")
        public = public_rounds(row, rounds=config.ale_feedback["rounds"])
        if audit_path is not None:
            write_json(audit_path, _private_audit(row, public, task_id=task_id))
        return public
    finally:
        runner.teardown()
