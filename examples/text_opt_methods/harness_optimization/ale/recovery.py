"""Read a stopped matched ALE baseline without replaying completed official work."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

_PUBLIC_KEYS = (
    "evaluation_mode",
    "absolute_score",
    "judge_result",
    "allow_score_non_ac",
    "score_type",
    "public_seed_count",
    "reported_case_count",
    "source_sha256",
)
_TASK_KEYS = (
    "problem_id",
    "lite_version",
    "code_language",
    "judge_version",
    "ale_bench_version",
    "score_type",
    "public_seed_count",
    "public_seeds_digest",
    "private_seeds_digest",
)


@dataclass(frozen=True)
class BaselineRecovery:
    prefix: dict
    origin: dict


def _owned_file(root, relative):
    cursor = root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("ALE recovery refuses symlinked evidence")
    if not cursor.is_file():
        raise FileNotFoundError(cursor)
    return cursor


def _read_record(diana, expected_sha256):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256 or ""):
        raise ValueError("ALE recovery requires the original Diana JSONL SHA-256")
    entries = list(diana.glob("*.jsonl"))
    if len(entries) != 1 or not re.fullmatch(r"[0-9a-f]+", entries[0].stem):
        raise ValueError("Expected one original Diana execution with a single task record")
    run_id = entries[0].stem
    lock = _owned_file(diana, Path(".run-leases", f"{run_id}.lock"))
    with lock.open("rb") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Previous Diana execution is still active") from exc
        record_path = _owned_file(diana, Path(entries[0].name))
        # Native historical receipts include extended transcripts. Read the
        # single record once, but keep only the explicitly public projection.
        with record_path.open("rb") as stream:
            raw = stream.read(512 * 1024 * 1024 + 1)
        if len(raw) > 512 * 1024 * 1024:
            raise ValueError("Archived Diana task record is too large for automatic recovery")
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("Original Diana receipt does not match the supplied SHA-256")
        return run_id, json.loads(raw)


def _solver_identity(solver):
    # Endpoint ports are per-run scoped relays. The native image is rebuilt
    # for the reviewed Diana retry fix; record both digests in the lineage.
    return {key: value for key, value in solver.items() if key not in {"api_base", "image"}}


def _validate_experiment_source(previous, current):
    # Historical matched archives predate the example source digest. They
    # still need the same explicit receipt and all original identity checks.
    if "experiment_source_sha256" in previous:
        source = previous["experiment_source_sha256"]
        if (
            not isinstance(source, str)
            or re.fullmatch(r"[0-9a-f]{64}", source) is None
            or source != current.get("experiment_source_sha256")
        ):
            raise ValueError("Matched ALE recovery changed the experiment source")


def load_baseline_recovery(previous_output, *, identity, method, task, receipt_sha256):
    """Bind archived official receipts to the same recipe, task and public solver prefix."""
    previous = Path(previous_output).absolute()
    if previous.is_symlink() or not previous.is_dir() or (previous / "summary.json").exists():
        raise ValueError("Recovery requires an unfinished matched ALE output")
    if [path.name for path in previous.glob("measurement-*")] != ["measurement-00"]:
        raise ValueError("Only recovery before the first outer proposal is supported")
    old = json.loads(_owned_file(previous, Path("manifest.json")).read_text())
    _validate_experiment_source(old, identity)
    for field in ("task", "recipe_sha256", "benchmark", "scorer", "ale_feedback"):
        if old.get(field) != identity[field]:
            raise ValueError(f"Matched ALE recovery changed {field}")
    if old.get("method") != method or _solver_identity(old["solver"]) != _solver_identity(
        identity["solver"]
    ):
        raise ValueError("Matched ALE recovery changed the method or solver settings")
    old_runtime = old.get("runtime", {})
    if old_runtime.get("mode") != "verified" or old_runtime.get("package") != "alphadiana":
        raise ValueError("Old receipts must come from a verified AlphaDiana run")
    base = previous / "measurement-00"
    if any((base / name).exists() for name in ("public.json", "private-audit.json")):
        raise ValueError("Cannot recover an already completed baseline or repeat its private audit")
    start = json.loads(_owned_file(previous, Path("measurement-00/harness.json")).read_text())
    if (
        start.get("system_prompt") != old["solver"]["system_prompt"]
        or start.get("extension") is not None
    ):
        raise ValueError("Archive does not contain the starting harness")
    diana = base / "diana"
    if base.is_symlink() or diana.is_symlink():
        raise ValueError("ALE recovery refuses symlinked measurements")
    run_id, row = _read_record(diana, receipt_sha256)
    if (
        row.get("run_id") != run_id
        or row.get("task_id") != task.task_id
        or row.get("agent_name") != "pi"
        or row.get("sample_index") != 0
        or row.get("num_samples") != 1
        or not row.get("error")
        or row.get("score") is not None
        or row.get("score_metadata")
        or row.get("problem") != task.problem
        or any(row.get("task_metadata", {}).get(k) != task.metadata.get(k) for k in _TASK_KEYS)
    ):
        raise ValueError("Diana record is not a stopped execution for the same official task")
    metadata = row["metadata"]
    if metadata.get("image") != old["solver"]["image"]:
        raise ValueError("Original Diana receipt used a different solver image")
    feedback = metadata["ale_feedback"]
    rounds = feedback["rounds"]
    if "outcome" in feedback or not 1 <= len(rounds) < identity["ale_feedback"]["rounds"]:
        raise ValueError("Expected a strict prefix of completed public rounds")

    prefix = _project_public_prefix(diana, run_id, task, rounds)
    return BaselineRecovery(
        prefix=prefix,
        origin={
            "schema": "alphahebe.ale-prefix-recovery.v1",
            "previous_output": str(previous),
            "receipt_sha256": receipt_sha256,
            "diana_run_id": run_id,
            "attempt_id": row.get("attempt_id"),
            "prior_diana": old_runtime["commit"],
            "prior_solver_image": old["solver"]["image"],
            "reused_rounds": len(rounds),
            "starts_at_round": len(rounds) + 1,
        },
    )


def _project_public_prefix(diana, run_id, task, rounds):
    """Project stopped official rounds and bind each judged source to saved bytes."""
    projected, sources = [], {}
    for index, record in enumerate(rounds, 1):
        if type(record.get("round")) is not int or record["round"] != index:
            raise ValueError("Saved ALE rounds must be contiguous from round one")
        saved = {k: record[k] for k in ("round", "finish_reason", "token_usage", "wall_time_sec")}
        if record.get("outcome") == "no_submission":
            if "public" in record or "source_sha256" in record:
                raise ValueError("Unsubmitted ALE round cannot carry a source or judge result")
            saved["outcome"] = "no_submission"
        else:
            public = record["public"]
            if public["evaluation_mode"] != "public":
                raise ValueError("Only public receipts can seed an ALE recovery")
            saved["public"] = {key: public[key] for key in _PUBLIC_KEYS}
            saved["public"]["case_results"] = [
                {key: case[key] for key in ("verdict", "absolute_score", "message")}
                for case in public["case_results"]
            ]
            source_path = _owned_file(
                diana,
                Path(
                    run_id, "artifacts", task.task_id, "workspace", f"round-{index}", "solution.cpp"
                ),
            )
            with source_path.open("rb") as stream:
                source = stream.read(512 * 1024 + 1)
            source_sha256 = hashlib.sha256(source).hexdigest()
            if (
                not 0 < len(source) <= 512 * 1024
                or source_sha256 != record.get("source_sha256")
                or source_sha256 != public.get("source_sha256")
            ):
                raise ValueError(f"Saved ALE source does not match public round {index}")
            sources[str(index)] = source.decode("utf-8")
            saved["source_sha256"] = source_sha256
        projected.append(saved)

    return {"task_id": task.task_id, "rounds": projected, "sources": sources}
