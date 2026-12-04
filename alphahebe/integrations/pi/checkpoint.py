"""Parse caller-owned Pi snapshots without launching a model runtime."""

from __future__ import annotations

import hashlib
import json
import uuid

from alphahebe._internal.json_value import same_json


def session_checkpoint(checkpoint: dict | None, binding: dict) -> dict:
    if checkpoint is None:
        return {
            "schema": "alphahebe.pi-session.v1",
            "session_id": str(uuid.uuid4()),
            "binding": binding,
            "messages": [],
            "tool_receipts": [],
            "provider_dispatches": 0,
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
    dispatches = state.get("provider_dispatches")
    if dispatches is None:
        if binding["identity"].get("max_model_calls") is not None and state["messages"]:
            raise ValueError("Bounded Pi checkpoint lacks a durable provider dispatch count")
        state["provider_dispatches"] = 0
    elif type(dispatches) is not int or dispatches < 0:
        raise ValueError("Malformed Pi provider dispatch count")
    limit = binding["identity"].get("max_model_calls")
    if limit is not None and state["provider_dispatches"] > limit:
        raise ValueError("Pi checkpoint exceeds its model-call budget")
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
    if "pi_entries" in state:
        entries = state["pi_entries"]
        count = state.get("pi_entries_message_count")
        if (
            not isinstance(entries, list)
            or not entries
            or not isinstance(entries[0], dict)
            or entries[0].get("type") != "session"
            or entries[0].get("id") != state["session_id"]
            or type(count) is not int
            or not 0 <= count <= len(state["messages"])
        ):
            raise ValueError("Malformed Pi native session header")
        known_messages = {
            json.dumps(message, sort_keys=True, allow_nan=False)
            for message in state["messages"][:count]
        }
        entry_ids = set()
        omitted_targets = set()
        for entry in entries[1:]:
            if (
                not isinstance(entry, dict)
                or entry.get("type")
                not in {
                    "message",
                    "compaction",
                    "context_edit",
                    "model_change",
                    "thinking_level_change",
                }
                or not isinstance(entry.get("id"), str)
                or entry["id"] in entry_ids
                or entry.get("parentId") is not None
                and entry["parentId"] not in entry_ids
            ):
                raise ValueError("Malformed Pi native session entry chain")
            message = (
                entry.get("message") if entry["type"] == "message" else entry.get("systemMessage")
            )
            if isinstance(message, dict) and message.get("role") == "system":
                system_preamble = (message.get("sections") or {}).get("preamble")
                expected = {
                    "role": "system",
                    "content": "",
                    "timestamp": message.get("timestamp"),
                    "sections": {
                        "preamble": system_preamble,
                        "cwd": "<cwd>\n/alphahebe-controlled-context\n</cwd>",
                    },
                }
                if binding["tools"]:
                    expected["toolsAdded"] = [
                        {k: tool[k] for k in ("name", "description", "parameters")}
                        for tool in binding["tools"]
                    ]
                if (
                    not isinstance(system_preamble, str)
                    or hashlib.sha256(system_preamble.encode()).hexdigest()
                    != binding.get("sdk_preamble_sha256")
                    or not same_json(message, expected)
                ):
                    raise ValueError(
                        "Pi checkpoint system message differs from the bound prompt or tools"
                    )
            elif (
                entry["type"] == "message"
                and json.dumps(message, sort_keys=True, allow_nan=False) not in known_messages
            ):
                raise ValueError("Pi native entry differs from the recorded message history")
            elif "systemMessage" in entry and entry["type"] == "compaction":
                raise ValueError("Malformed Pi compaction system message")
            if (
                entry["type"] == "message"
                and message["role"] == "assistant"
                and message.get("stopReason") in {"error", "aborted"}
            ):
                omitted_targets.add(entry["id"])
            if entry["type"] == "context_edit" and (
                entry.get("targetId") not in omitted_targets
                or "replacement" not in entry
                or entry["replacement"] is not None
            ):
                raise ValueError("Pi context edit must omit a failed provider message")
            if entry.get("type") == "compaction" and (
                not isinstance(entry.get("summary"), str)
                or entry.get("firstKeptEntryId") not in entry_ids | {entry["id"]}
            ):
                raise ValueError("Malformed Pi native compaction entry")
            entry_ids.add(entry["id"])
    completed_turns = sum(
        message["role"] == "assistant" and message.get("stopReason") not in {"error", "aborted"}
        for message in state["messages"]
    )
    if dispatches is not None and state["provider_dispatches"] < completed_turns:
        raise ValueError("Pi dispatch count is smaller than completed model turns")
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


def checkpoint_usage(messages: list[dict], usage: dict, entries: list[dict] | None = None) -> dict:
    """Include finalized failures omitted from the retry's live SDK context."""
    assistants = [message for message in messages if message["role"] == "assistant"]
    measured = [
        message["usage"]
        for message in messages
        if message["role"] in {"assistant", "toolResult"} and isinstance(message.get("usage"), dict)
    ]
    summaries = [
        entry["usage"]
        for entry in entries or []
        if entry.get("type") in {"compaction", "branch_summary"}
        and isinstance(entry.get("usage"), dict)
    ]
    measured.extend(summaries)
    tokens = {
        name: sum(item.get(name, 0) for item in measured)
        for name in ("input", "output", "cacheRead", "cacheWrite")
    }
    return {
        **usage,
        **tokens,
        "total": sum(tokens.values()),
        "model_calls": len(assistants),
        "compaction_model_calls": len(summaries),
        "tool_calls": sum(
            block.get("type") == "toolCall"
            for message in assistants
            for block in message["content"]
        ),
        "reported_cost": None
        if usage["reported_cost"] is None
        else sum(item.get("cost", {}).get("total", 0) for item in measured),
    }
