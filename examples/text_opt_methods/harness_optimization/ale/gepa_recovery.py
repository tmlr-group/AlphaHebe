"""Verify a stopped matched GEPA run and its first candidate's public evidence."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.source_search import validate_prompt_text
from alphahebe.integrations.diana.benchmarks.ale_bench import (
    _FINISH_REASONS,
    _finite,
    _judged_round,
    _public_costs,
    public_rounds,
)
from examples.text_opt_methods.harness_optimization.ale.recovery import (
    _TASK_KEYS,
    _owned_file,
    _project_public_prefix,
    _read_record,
    _validate_experiment_source,
)
from examples.text_opt_methods.harness_optimization.ale.rounds import _private_audit

_MAX_METADATA_BYTES = 2 * 1024 * 1024
_MAX_SOURCE_BYTES = 512 * 1024
_FAILURE_STAGES = ("selected", "launched", "task_json_written")


@dataclass(frozen=True)
class GepaRecovery:
    public: dict
    private_audit: dict
    proposal: str
    origin: dict
    candidate_prefix: dict | None = None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bounded_bytes(root: Path, relative: Path, *, limit: int = _MAX_METADATA_BYTES) -> bytes:
    with _owned_file(root, relative).open("rb") as handle:
        value = handle.read(limit + 1)
    if len(value) > limit:
        raise ValueError("GEPA recovery evidence exceeds the supported size")
    return value


def _object(root: Path, relative: Path) -> dict:
    value = json.loads(_bounded_bytes(root, relative))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object in GEPA recovery evidence")
    return value


def _binding(manifest, optimizer):
    """Remove only the ephemeral port of the explicitly shared local relay."""
    solver = dict(manifest["solver"])
    parsed = urlsplit(solver["api_base"])
    port = parsed.port
    if port is None or solver["api_base"] != f"http://10.0.2.2:{port}/v1":
        raise ValueError("GEPA recovery requires the scoped solver relay endpoint")
    reflection = dict(optimizer["reflection"])
    endpoint_digest = _sha(f"http://127.0.0.1:{port}/v1".encode())
    if reflection.pop("endpoint_digest", None) != endpoint_digest:
        raise ValueError("GEPA reflection does not use the same scoped local relay")
    solver.pop("api_base")
    return solver, {**optimizer, "reflection": reflection}


def _measurement_key(old, harness):
    identity = {k: v for k, v in old.items() if k not in {"method", "optimizer"}}
    return digest(
        {
            "measurement": identity,
            "version": {k: harness[k] for k in ("system_prompt", "extension")},
        }
    )


def _validate_run(diana, run_id, row, *, old, task, prompt, baseline):
    manifest = _object(diana, Path(run_id, "run_manifest.json"))
    expected = {
        "run_id": run_id,
        "task_id": task.task_id,
        "agent_name": "pi",
        "agent_version": "1.5.0",
        "benchmark_name": "ale_bench",
        "scorer_name": "ale_bench",
        "num_samples": 1,
    }
    metadata = row.get("metadata", {})
    stable_task = {k: task.metadata[k] for k in _TASK_KEYS}
    if (
        any(row.get(k) != v for k, v in expected.items())
        or type(row.get("sample_index")) is not int
        or row["sample_index"] != 0
        or row.get("problem") != task.problem
        or not re.fullmatch(r"[0-9a-f]{32}", row.get("attempt_id") or "")
        or {k: row.get("task_metadata", {}).get(k) for k in _TASK_KEYS} != stable_task
        or metadata.get("runtime") != "podman"
        or metadata.get("image") != old["solver"]["image"]
        or metadata.get("candidate_digest") is not None
    ):
        raise ValueError("GEPA recovery changed the archived Diana task or runtime")

    agent = manifest.get("agent_identity", {})
    settings = agent.get("settings", {})
    contract = manifest.get("task_contract", {})
    feedback = dict(contract.get("ale_feedback", {}))
    if baseline and "resume_prefix" in feedback:
        # The old matched run may already have recovered the baseline from
        # Diana. Its authoritative final JSONL binds the completed five rounds.
        feedback.pop("resume_prefix")
    recorded_task = manifest.get("task_metadata_by_id", {}).get(task.task_id, {})
    if (
        any(manifest.get(k) != v for k, v in expected.items() if k != "task_id")
        or manifest.get("expected_task_ids") != [task.task_id]
        or {k: recorded_task.get(k) for k in _TASK_KEYS} != stable_task
        or agent.get("schema") != "alphadiana.pi-settings.v2"
        or {k: v for k, v in settings.items() if k != "api_key"}
        != {**old["solver"], "system_prompt": prompt}
        or contract.get("schema") != "diana.task-contract.v1"
        or contract.get("benchmark", {}).get("name") != "ale_bench"
        or contract.get("benchmark", {}).get("config")
        != {**old["benchmark"], "problem_ids": [old["task"]]}
        or contract.get("scorer", {}).get("name") != "ale_bench"
        or contract.get("scorer", {}).get("config") != old["scorer"]
        or feedback != old["ale_feedback"]
    ):
        raise ValueError("Archived Diana manifest does not bind the same harness and judge")


def _confirmed_source(diana, run_id, task, name, expected_sha256):
    path = Path(run_id, "artifacts", task.task_id, "workspace", name)
    source = _bounded_bytes(diana, path, limit=_MAX_SOURCE_BYTES)
    if not source.strip() or _sha(source) != expected_sha256:
        raise ValueError("Archived baseline source does not match its official score")


def _load_baseline(previous, start, old, task, baseline_sha256):
    base = Path("measurement-00")
    diana = _owned_file(previous, base / "harness.json").parent / "diana"
    if diana.is_symlink():
        raise ValueError("GEPA recovery refuses symlinked Diana evidence")
    run_id, row = _read_record(diana, baseline_sha256)
    _validate_run(diana, run_id, row, old=old, task=task, prompt=start, baseline=True)
    if (
        row.get("score_status") != "valid_scored"
        or row.get("score_status_source") != "recorded"
        or row.get("error")
    ):
        raise ValueError("Archived baseline did not finish official scoring")
    public = public_rounds(row, rounds=old["ale_feedback"]["rounds"])
    measurement_id = _measurement_key(old, {"system_prompt": start, "extension": None})
    if _object(previous, base / "public.json") != {
        **public,
        "measurement_id": measurement_id,
        "path": "measurement-00",
    }:
        raise ValueError("Archived baseline public receipt differs from the sealed Diana row")
    for entry in public["rounds"]:
        if "source_sha256" in entry:
            _confirmed_source(
                diana, run_id, task, f"round-{entry['round']}/solution.cpp", entry["source_sha256"]
            )
    audit = _private_audit(row, public, task_id=old["task"])
    if (
        audit["status"] != "completed"
        or audit != _object(previous, base / "private-audit.json")
        or row["score_metadata"].get("submission_path") != "solution.cpp"
    ):
        raise ValueError("Archived private audit differs from the selected baseline submission")
    _confirmed_source(diana, run_id, task, "solution.cpp", audit["source_sha256"])
    return public, audit, run_id


def _stopped_candidate(previous, old, task, proposal, *, receipt_sha256=None):
    base = previous / "measurement-01"
    _owned_file(previous, Path("measurement-01", "harness.json"))
    diana = base / "diana"
    if diana.is_symlink() or any(
        (base / name).exists() or (base / name).is_symlink()
        for name in ("public.json", "private-audit.json")
    ):
        raise ValueError("GEPA candidate must not have a public or private judgment")
    if receipt_sha256 is None:
        records = list(diana.glob("*.jsonl"))
        if len(records) != 1:
            raise ValueError("Expected one stopped GEPA candidate attempt")
        receipt_sha256 = _sha(_bounded_bytes(diana, Path(records[0].name)))
    run_id, row = _read_record(diana, receipt_sha256)
    _validate_run(diana, run_id, row, old=old, task=task, prompt=proposal, baseline=False)
    error = row.get("error")
    if (
        not isinstance(error, dict)
        or error.get("error_type") not in {"native_harness_execution", "native_harness_tokenize"}
        or row.get("score_status") != "runtime_error"
        or row.get("score_status_source") != "recorded"
        or row.get("score") is not None
        or row.get("score_metadata")
    ):
        raise ValueError("GEPA candidate is not a stopped execution before final scoring")
    events = [
        json.loads(line)
        for line in _bounded_bytes(diana, Path(run_id, "lifecycle", f"{task.task_id}.jsonl"))
        .decode("utf-8")
        .splitlines()
    ]
    if tuple(event.get("stage") for event in events) != _FAILURE_STAGES or any(
        event.get("run_id") != run_id
        or event.get("task_id") != task.task_id
        or type(event.get("sample_index")) is not int
        or event["sample_index"] != 0
        for event in events
    ):
        raise ValueError("GEPA candidate lifecycle does not prove a stopped unjudged attempt")
    return diana, run_id, row, receipt_sha256


def _confirm_first_proposal(previous, proposal, score):
    # The matched launcher did not set run_dir. Use only the old diagnostic
    # log and never deserialize its nearby gepa_state.bin.
    root = previous.parent
    pattern = "outputs/optimize_anything/gepa-*/gepa/*/gepa_state/run_log.txt"
    logs = list(root.glob(pattern))
    if len(logs) != 1:
        raise ValueError("Expected one original GEPA proposal log")
    raw = _bounded_bytes(root, logs[0].relative_to(root))
    prefix = (
        f"Iteration 0: Base program full valset score: {score} over 1 / 1 examples\n"
        f"Iteration 1: Selected program 0 score: {score}\n"
        f"Iteration 1: Proposed new text for current_candidate: {proposal}\n"
        "Iteration 1: Exception during optimization: "
        "Diana did not complete the public feedback loop\n"
    )
    archived = raw.decode("utf-8")
    if not archived.startswith(prefix) or re.search(
        r"(?m)^Iteration [0-9]+:", archived[len(prefix) :]
    ):
        raise ValueError("Saved prompt does not match the archived first GEPA proposal")
    return _sha(raw)


def _unfinished_manifest(previous):
    if (
        previous.is_symlink()
        or not previous.is_dir()
        or any(
            (previous / name).exists() or (previous / name).is_symlink()
            for name in ("summary.json", "method.json")
        )
        or {p.name for p in previous.glob("measurement-*")} != {"measurement-00", "measurement-01"}
    ):
        raise ValueError("Expected an unfinished GEPA run with only baseline and candidate one")
    return _object(previous, Path("manifest.json"))


def _archived_harnesses(previous, old):
    harnesses = [
        _object(previous, Path(f"measurement-{index:02d}", "harness.json")) for index in (0, 1)
    ]
    if (
        any(
            set(harness) != {"system_prompt", "extension", "measurement_id"}
            or harness["extension"] is not None
            or harness["measurement_id"] != _measurement_key(old, harness)
            for harness in harnesses
        )
        or harnesses[0]["system_prompt"] != old["solver"]["system_prompt"]
    ):
        raise ValueError("Archived GEPA harness identity changed")
    return harnesses


def _candidate_checkpoint(previous, receipt_sha256, *, identity, optimizer, task, recovery):
    manifest = _unfinished_manifest(previous)
    if manifest.get("gepa_recovery") != recovery.origin:
        raise ValueError("Candidate checkpoint does not descend from the sealed GEPA archive")
    _validate_experiment_source(manifest, identity)
    recorded = {
        k: v
        for k, v in manifest.items()
        if k
        not in {
            "method",
            "gepa_recovery",
            "solver",
            "optimizer",
        }
    }
    expected = {k: v for k, v in identity.items() if k != "solver"}
    if "experiment_source_sha256" not in manifest:
        expected.pop("experiment_source_sha256", None)
    if (
        manifest.get("method") != "gepa"
        or digest(recorded) != digest(expected)
        or digest(_binding(manifest, manifest["optimizer"]))
        != digest(_binding(identity, optimizer))
    ):
        raise ValueError(
            "Candidate checkpoint changed the task, recipe, solver or reflection settings"
        )

    baseline, candidate = _archived_harnesses(previous, manifest)
    if candidate["system_prompt"] != recovery.proposal:
        raise ValueError("Candidate checkpoint does not contain the sealed GEPA proposal")
    base = Path("measurement-00")
    if (
        _object(previous, base / "public.json")
        != {
            **recovery.public,
            "measurement_id": baseline["measurement_id"],
            "path": base.name,
        }
        or _object(previous, base / "private-audit.json") != recovery.private_audit
    ):
        raise ValueError("Candidate checkpoint changed the original GEPA baseline evidence")
    proposal_log_sha256 = _confirm_first_proposal(
        previous, recovery.proposal, recovery.public["search_reward"]
    )
    diana, run_id, row, _ = _stopped_candidate(
        previous, manifest, task, recovery.proposal, receipt_sha256=receipt_sha256
    )
    feedback = row["metadata"].get("ale_feedback")
    rounds = feedback.get("rounds") if isinstance(feedback, dict) else None
    if (
        not isinstance(rounds, list)
        or set(feedback) != {"rounds"}
        or len(rounds) != manifest["ale_feedback"]["rounds"] - 1
        or not rounds
    ):
        raise ValueError(
            "Expected official candidate public receipts with only the final round pending"
        )
    sanitized = []
    for entry in rounds:
        if (
            not isinstance(entry, dict)
            or "outcome" in entry
            or entry.get("finish_reason") not in _FINISH_REASONS
        ):
            raise ValueError("Expected one official public judgment per saved candidate round")
        judge = entry.get("public")
        if (
            not isinstance(judge, dict)
            or judge.get("submission_source") != "workspace"
            or judge.get("submission_path") != "solution.cpp"
            or judge.get("reported_case_count") != task.metadata["public_seed_count"]
            or not isinstance(judge.get("case_results"), list)
            or any(
                not isinstance(case, dict)
                or not _finite(case.get("absolute_score"))
                or "message" not in case
                or (case["message"] is not None and not isinstance(case["message"], str))
                for case in judge["case_results"]
            )
        ):
            raise ValueError("Invalid official public judge receipt in candidate checkpoint")
        _, direction, _ = _judged_round(entry)
        costs = _public_costs(entry)
        if direction != task.metadata["score_type"] or "wall_time_sec" not in costs:
            raise ValueError("Candidate checkpoint changed score direction or has invalid costs")
        sanitized.append(
            {
                **entry,
                "token_usage": costs.get("token_usage", {}),
            }
        )
    prefix = _project_public_prefix(diana, run_id, task, sanitized)
    return prefix, {
        "previous_output": str(previous),
        "receipt_sha256": receipt_sha256,
        "diana_run_id": run_id,
        "attempt_id": row["attempt_id"],
        "measurement_id": candidate["measurement_id"],
        "reused_rounds": len(rounds),
        "starts_at_round": len(rounds) + 1,
        "proposal_log_sha256": proposal_log_sha256,
    }


def load_gepa_recovery(
    previous_output,
    *,
    identity,
    optimizer,
    task,
    baseline_sha256,
    proposal_sha256,
    candidate_checkpoint=None,
    candidate_receipt_sha256=None,
) -> GepaRecovery:
    """Load verified inputs for a linked GEPA run without mutating its archives."""
    if (candidate_checkpoint is None) != (candidate_receipt_sha256 is None):
        raise ValueError(
            "Candidate checkpoint and its original Diana receipt SHA-256 are both required"
        )
    previous = Path(previous_output).absolute()
    old = _unfinished_manifest(previous)
    if old.get("method") != "gepa":
        raise ValueError("Only matched GEPA has first-proposal recovery")
    _validate_experiment_source(old, identity)
    for field in ("task", "recipe_sha256", "benchmark", "scorer", "ale_feedback", "runtime"):
        if digest(old.get(field)) != digest(identity[field]):
            raise ValueError(f"GEPA recovery changed {field}")
    runtime = old["runtime"]
    if runtime.get("mode") != "verified" or runtime.get("package") != "alphadiana":
        raise ValueError("GEPA recovery requires verified Diana runtime provenance")
    if digest(_binding(old, old["optimizer"])) != digest(_binding(identity, optimizer)):
        raise ValueError("GEPA recovery changed solver or reflection settings")

    baseline = old["solver"]["system_prompt"]
    harnesses = _archived_harnesses(previous, old)
    proposal = harnesses[1]["system_prompt"]
    if (
        validate_prompt_text(proposal) != proposal
        or not proposal
        or proposal == baseline
        or _sha(proposal.encode("utf-8")) != proposal_sha256
    ):
        raise ValueError("Saved GEPA candidate does not match its canonical prompt SHA-256")

    public, private_audit, baseline_run = _load_baseline(
        previous, baseline, old, task, baseline_sha256
    )
    log_sha256 = _confirm_first_proposal(previous, proposal, public["search_reward"])
    _, candidate_run, row, failed_sha256 = _stopped_candidate(previous, old, task, proposal)
    if row["metadata"].get("ale_feedback") != {"rounds": []}:
        raise ValueError("GEPA candidate did not fail before completing its first inner round")
    recovery = GepaRecovery(
        public=public,
        private_audit=private_audit,
        proposal=proposal,
        origin={
            "schema": "alphahebe.matched-gepa-recovery.v1",
            "previous_output": str(previous),
            "baseline_diana_run_id": baseline_run,
            "baseline_sha256": baseline_sha256,
            "baseline_measurement_id": harnesses[0]["measurement_id"],
            "proposal_sha256": proposal_sha256,
            "proposal_log_sha256": log_sha256,
            "proposal_ordinal": 1,
            "candidate_measurement_id": harnesses[1]["measurement_id"],
            "candidate_diana_run_id": candidate_run,
            "candidate_attempt_id": row["attempt_id"],
            "failed_candidate_sha256": failed_sha256,
            "reused_rounds": len(public["rounds"]),
        },
    )
    if candidate_checkpoint is None:
        return recovery
    prefix, checkpoint = _candidate_checkpoint(
        Path(candidate_checkpoint).absolute(),
        candidate_receipt_sha256,
        identity=identity,
        optimizer=optimizer,
        task=task,
        recovery=recovery,
    )
    return GepaRecovery(
        public,
        private_audit,
        proposal,
        recovery.origin
        | {
            "candidate_checkpoint": checkpoint,
        },
        prefix,
    )
