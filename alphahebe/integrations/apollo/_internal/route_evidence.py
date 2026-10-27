"""Bind actual rollout expert choices to exact Diana model calls."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np


def save_routes(directory, call_id, native, turn, publication, identity):
    routes = np.asarray(native.routed_experts)
    expected = len(turn.prompt_token_ids) + len(turn.response_token_ids) - 1
    if routes.shape != (expected, 40, 8) or routes.dtype.kind not in "iu":
        raise ValueError(
            "actual Qwen rollout routes must cover prompt + response - 1, 40 layers, top-8"
        )
    if np.any(routes >= 256) or np.any(routes < 0):
        raise ValueError("rollout expert id outside Qwen's 256 experts")
    if np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0):
        raise ValueError("duplicate expert choices indicate incomplete route capture")
    path = directory / f"{call_id}.routes.npy"
    with path.open("xb") as target:
        np.save(target, routes.astype(np.int16), allow_pickle=False)
    record = {
        "source": "actual_vllm_generation",
        "publication": publication,
        "identity": identity,
        "call_id": call_id,
        "turn": asdict(turn),
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "shape": list(routes.shape),
    }
    with (directory / f"{call_id}.routes.json").open("x") as target:
        json.dump(record, target, allow_nan=False)


def load_route_rows(directory, indexed_turns, publication, prompt_length, response_length):
    """Reject stale, shifted, duplicate or missing calls before entering the actor."""
    records = {}
    for path in directory.glob("*.routes.json"):
        record = json.loads(path.read_text())
        key = tuple(record["identity"][name] for name in ("task_id", "sample_index", "turn_index"))
        if key in records:
            raise ValueError("duplicate rollout route identity")
        records[key] = record
    rows, references = [], []
    for sample, index, turn in indexed_turns:
        key = (sample.task_id, sample.sample_index, index)
        record = records.pop(key, None)
        # JSON round-trip normalizes frozen tuples without changing token/LP values.
        expected_turn = json.loads(json.dumps(asdict(turn)))
        if (
            record is None
            or record["publication"] != publication
            or record["turn"] != expected_turn
        ):
            raise ValueError("rollout route identity, publication or exact token trace mismatch")
        if record["source"] != "actual_vllm_generation":
            raise ValueError("routes must originate in the actual generation")
        path = directory / record["file"]
        if (
            path.parent != directory
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
        ):
            raise ValueError("rollout route artifact digest mismatch")
        routes = np.load(path, allow_pickle=False)
        length = len(turn.prompt_token_ids) + len(turn.response_token_ids) - 1
        if routes.shape != (length, 40, 8) or routes.dtype != np.int16:
            raise ValueError("rollout route artifact shape/dtype mismatch")
        row = np.full((prompt_length + response_length, 40, 8), -1, dtype=np.int16)
        start = prompt_length - len(turn.prompt_token_ids)
        row[start : start + length] = routes
        rows.append(row)
        references.append(
            {
                "identity": record["identity"],
                "call_id": record["call_id"],
                "sha256": record["sha256"],
            }
        )
    if records:
        raise ValueError("unconsumed route calls: Diana trajectory and generation ledger differ")
    return np.stack(rows), references
