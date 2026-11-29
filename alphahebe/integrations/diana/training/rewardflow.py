"""Diana training-record contract for RewardFlow state transitions."""

import hashlib
import math

from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes

SCHEMA = "alphahebe.diana-rewardflow.v1"


def turn_digest(turn):
    return hashlib.sha256(
        canonical_bytes([turn.prompt_token_ids, turn.response_token_ids, turn.response_mask])
    ).hexdigest()


def identity_capture(turn, action):
    """Use the exact public prompt as the state for an attested single-turn task."""
    return {
        "schema": SCHEMA,
        "environment": "identity",
        "turns": [
            {
                "token_sha256": turn_digest(turn),
                "observation": hashlib.sha256(canonical_bytes(turn.prompt_token_ids)).hexdigest(),
                "action": action,
                "action_span": [0, len(turn.response_token_ids)],
            }
        ],
    }


def project_rewardflow(records, batch):
    """Bind environment observations and action spans to native scored turns."""
    captures = {
        (record["task_id"], record["sample_index"]): record["metadata"].get("hebe_rewardflow")
        for record in records
    }
    projected = []
    for sample in batch.samples:
        capture = captures[(sample.task_id, sample.sample_index)]
        if not isinstance(capture, dict) or capture.get("schema") != SCHEMA:
            raise ValueError("RewardFlow requires environment metadata for every trajectory")
        environment = capture.get("environment")
        if environment not in ("identity", "alfworld", "webshop"):
            raise ValueError("unsupported RewardFlow environment")
        turns = capture.get("turns")
        if not isinstance(turns, (tuple, list)) or len(turns) != len(sample.turns):
            raise ValueError("RewardFlow metadata must cover every retained turn")
        for state, turn in zip(turns, sample.turns, strict=True):
            _validate_turn(state, turn, environment)
        terminal = capture.get("terminal_observation")
        if terminal is not None and not isinstance(terminal, str):
            raise ValueError("RewardFlow terminal observation must be text")
        if not isinstance(capture.get("terminal_state_context", {}), dict):
            raise ValueError("RewardFlow terminal state context must be a mapping")
        canonical_bytes(capture)
        projected.append(capture)
    return projected


def _validate_turn(state, turn, environment):
    if not isinstance(state, dict) or state.get("token_sha256") != turn_digest(turn):
        raise ValueError("RewardFlow state is not bound to the captured token turn")
    if not isinstance(state.get("observation"), str) or not isinstance(state.get("action"), str):
        raise ValueError("RewardFlow requires textual observations and actions")
    span = state.get("action_span")
    if (
        not isinstance(span, (tuple, list))
        or len(span) != 2
        or any(type(position) is not int for position in span)
        or not 0 <= span[0] < span[1] <= len(turn.response_token_ids)
        or not all(turn.response_mask[span[0] : span[1]])
    ):
        raise ValueError("RewardFlow action span must cover sampled response tokens")
    valid = state.get("is_env_action_valid")
    if (valid is not None or environment != "identity") and type(valid) is not bool:
        raise ValueError("RewardFlow tool environments require explicit action validity")
    if not isinstance(state.get("state_context", {}), dict):
        raise ValueError("RewardFlow state context must be a mapping")
    reward = state.get("reward", 0.0)
    if type(reward) not in (int, float) or not math.isfinite(reward):
        raise ValueError("RewardFlow transition reward must be finite")
