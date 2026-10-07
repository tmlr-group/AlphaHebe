"""Parse caller-owned Pi snapshots without launching a model runtime."""

from __future__ import annotations

import json
import uuid


def same_json(left: object, right: object) -> bool:
    """Compare JSON values without Python's ``True == 1`` shortcut."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def session_checkpoint(checkpoint: dict | None, binding: dict) -> dict:
    if checkpoint is None:
        return {
            "schema": "alphahebe.pi-session.v1",
            "session_id": str(uuid.uuid4()),
            "binding": binding,
            "messages": [],
            "tool_receipts": [],
            "phase": "running",
        }
    if not isinstance(checkpoint, dict):
        raise ValueError("Pi checkpoint must be a dictionary")
    state = json.loads(json.dumps(checkpoint, allow_nan=False))
    try:
        uuid.UUID(state["session_id"])
    except (KeyError, ValueError, TypeError, AttributeError):
        raise ValueError("Malformed Pi checkpoint session ID") from None
    if state.get("schema") != "alphahebe.pi-session.v1" or not same_json(
        state.get("binding"), binding
    ):
        raise ValueError("Pi checkpoint identity, prompt, skills, or tools changed")
    if not isinstance(state.get("messages"), list) or not isinstance(
        state.get("tool_receipts"), list
    ):
        raise ValueError("Malformed Pi checkpoint messages or tool receipts")
    if state.get("phase") not in {"running", "completed"}:
        raise ValueError("Malformed Pi checkpoint phase")
    if any(
        not isinstance(m, dict) or m.get("role") not in {"user", "assistant", "toolResult"}
        for m in state["messages"]
    ):
        raise ValueError("Malformed Pi checkpoint message")
    authorized = {tool["name"] for tool in binding["tools"]}
    calls = {}
    answered = set()
    for message in state["messages"]:
        if not isinstance(message.get("content"), list):
            raise ValueError("Malformed Pi checkpoint message content")
        if any(not isinstance(block, dict) for block in message["content"]):
            raise ValueError("Malformed Pi checkpoint content block")
        if message["role"] == "assistant":
            if message.get("stopReason") in {"error", "aborted", "length"}:
                continue
            for call in message["content"]:
                if call.get("type") != "toolCall":
                    continue
                call_id = call.get("id")
                if (
                    not isinstance(call_id, str)
                    or call_id in calls
                    or call.get("name") not in authorized
                    or not isinstance(call.get("arguments"), dict)
                ):
                    raise ValueError("Malformed or unauthorized Pi checkpoint tool call")
                calls[call_id] = call
        elif message["role"] == "toolResult":
            call_id = message.get("toolCallId")
            if (
                not isinstance(call_id, str)
                or call_id not in calls
                or call_id in answered
                or message.get("toolName") != calls[call_id]["name"]
            ):
                raise ValueError("Pi checkpoint tool result does not match its call")
            answered.add(call_id)
    ids = []
    for receipt in state["tool_receipts"]:
        if (
            not isinstance(receipt, dict)
            or not isinstance(receipt.get("id"), str)
            or not isinstance(receipt.get("arguments"), dict)
            or not isinstance(receipt.get("name"), str)
        ):
            raise ValueError("Malformed Pi checkpoint tool receipt")
        if "result" in receipt and not isinstance(receipt["result"], dict):
            raise ValueError("Malformed Pi checkpoint tool result")
        call = calls.get(receipt["id"])
        if (
            call is None
            or receipt["name"] != call["name"]
            or not same_json(receipt.get("model_arguments"), call["arguments"])
        ):
            raise ValueError("Pi checkpoint receipt does not match its tool call")
        ids.append(receipt["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate Pi checkpoint tool receipt")
    receipts = {receipt["id"]: receipt for receipt in state["tool_receipts"]}
    for message in state["messages"]:
        if message["role"] != "toolResult" or message.get("isError") is True:
            continue
        receipt = receipts.get(message["toolCallId"])
        try:
            content = "".join(
                block["text"] for block in message["content"] if block["type"] == "text"
            )
            result = json.loads(content)
        except (KeyError, TypeError, ValueError):
            raise ValueError("Malformed Pi checkpoint tool result content") from None
        if receipt is None or "result" not in receipt or not same_json(result, receipt["result"]):
            raise ValueError("Pi checkpoint tool feedback differs from its saved result receipt")
    if state["phase"] == "completed":
        result = state.get("result")
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("text"), str)
            or not isinstance(result.get("usage"), dict)
            or not state["messages"]
            or state["messages"][-1]["role"] != "assistant"
            or state["messages"][-1].get("stopReason") in {"error", "aborted", "length"}
            or set(calls) != answered
        ):
            raise ValueError("Malformed completed Pi checkpoint result")
    return state


def checkpoint_usage(messages: list[dict], usage: dict) -> dict:
    """Include finalized failures omitted from the retry's live SDK context."""
    assistants = [message for message in messages if message["role"] == "assistant"]
    measured = [
        message["usage"]
        for message in messages
        if message["role"] in {"assistant", "toolResult"} and isinstance(message.get("usage"), dict)
    ]
    tokens = {
        name: sum(item.get(name, 0) for item in measured)
        for name in ("input", "output", "cacheRead", "cacheWrite")
    }
    return {
        **usage,
        **tokens,
        "total": sum(tokens.values()),
        "model_calls": len(assistants),
        "tool_calls": sum(
            block.get("type") == "toolCall"
            for message in assistants
            for block in message["content"]
        ),
        "reported_cost": None
        if usage["reported_cost"] is None
        else sum(item.get("cost", {}).get("total", 0) for item in measured),
    }
