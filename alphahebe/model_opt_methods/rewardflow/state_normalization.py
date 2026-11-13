# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (RewardFlow) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Environment-aware state normalization owned entirely by RewardFlow.

Consume explicit environment context carried by Diana's training capture.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np

from .propagation import Transition

STATE_CONTEXT_KEY = "_rewardflow_state_context"
SUCCESS_TERMINAL_STATE = "Task completed successfully."
FAILED_TERMINAL_STATE = "Episode finished without task success."

_ACTION_BLOCK = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_CLICK_ACTION = re.compile(r"click\[(.*)]", re.IGNORECASE | re.DOTALL)
_TAKE_ACTION = re.compile(r"^take\s+(.+?)\s+from\s+", re.IGNORECASE)
_PUT_ACTION = re.compile(r"^(?:move|put)\s+(.+?)\s+(?:to|in|on)\s+", re.IGNORECASE)
_OBJECT_STATE_ACTION = re.compile(r"^(cool|heat|clean)\s+(.+?)\s+(?:with|using)\s+", re.IGNORECASE)

_WEBSHOP_NON_ATTRIBUTE_ACTIONS = {
    "back to search",
    "< prev",
    "description",
    "features",
    "reviews",
    "buy now",
}


def canonicalize_action(decoded_response: str) -> str:
    """Extract the environment action from a decoded model response."""

    matches = _ACTION_BLOCK.findall(decoded_response or "")
    if len(matches) == 1:
        return matches[0].strip()
    return (decoded_response or "").strip()


def _decode_action(step: dict[str, Any], tokenizer: Any, step_index: int) -> str:
    response = step.get("responses")
    if isinstance(response, str):
        decoded = response
    elif tokenizer is None or response is None:
        return f"step:{step_index}"
    else:
        try:
            decoded = str(tokenizer.decode(response, skip_special_tokens=True))
        except TypeError:
            decoded = str(tokenizer.decode(response))
    return canonicalize_action(decoded)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            unwrapped = item()
        except (TypeError, ValueError):
            return {}
        if isinstance(unwrapped, Mapping):
            return unwrapped
    return {}


def _environment_name(trajectory: list[dict[str, Any]]) -> str:
    for row in trajectory:
        info = _as_mapping(row.get("infos"))
        context = _as_mapping(row.get(STATE_CONTEXT_KEY))
        source = " ".join(
            str(value).casefold()
            for value in (
                row.get("data_source", ""),
                info.get("data_source", ""),
                context.get("environment", ""),
            )
        )
        if "alfworld" in source:
            return "alfworld"
        if "webshop" in source:
            return "webshop"
    return "identity"


def _format_inventory(held_objects: OrderedDict[str, None], object_states: dict[str, str]) -> str:
    if not held_objects:
        return "You are carrying nothing."
    objects = []
    for obj in held_objects:
        state = object_states.get(obj.casefold())
        objects.append(f"{obj} ({state}ed)" if state else obj)
    return f"You are carrying: {', '.join(objects)}."


def _row_inventory(row: dict[str, Any]) -> str | None:
    context = _as_mapping(row.get(STATE_CONTEXT_KEY))
    value = context.get("inventory_state", row.get("inventory_state"))
    return None if value is None else str(value)


def _update_alfworld_inventory(
    action: str,
    observation: str,
    held_objects: OrderedDict[str, None],
    object_states: dict[str, str],
) -> None:
    # ALFWorld reports unsuccessful commands through the observation. Do not
    # gate this on ``is_action_valid``: projection can mark a response invalid
    # for formatting reasons (for example a missing <think> block) while the
    # canonical command is still executed by the environment.
    if "Nothing happens" in observation:
        return

    take_match = _TAKE_ACTION.search(action)
    if take_match:
        obj = take_match.group(1).strip()
        held_objects.setdefault(obj, None)
        return

    put_match = _PUT_ACTION.search(action)
    if put_match:
        requested = put_match.group(1).strip().casefold()
        for obj in list(held_objects):
            if obj.casefold() == requested:
                del held_objects[obj]
                break
        return

    state_match = _OBJECT_STATE_ACTION.search(action)
    if state_match:
        state = state_match.group(1).casefold()
        obj = state_match.group(2).strip()
        object_states[obj.casefold()] = state
        held_objects.setdefault(obj, None)


def _record_inventory_context_diagnostic(
    diagnostics: dict[str, int] | None,
    *,
    context_inventory: str | None,
    inferred_inventory: str,
    rejected_action: bool,
) -> None:
    """Measure context drift without changing the selected inventory state."""

    if diagnostics is None or context_inventory is None:
        return
    diagnostics["alfworld_inventory_context_rows"] = (
        diagnostics.get("alfworld_inventory_context_rows", 0) + 1
    )
    if rejected_action:
        diagnostics["alfworld_rejected_action_context_rows"] = (
            diagnostics.get("alfworld_rejected_action_context_rows", 0) + 1
        )
    if context_inventory == inferred_inventory:
        return
    diagnostics["alfworld_inventory_context_mismatches"] = (
        diagnostics.get("alfworld_inventory_context_mismatches", 0) + 1
    )
    if rejected_action:
        diagnostics["alfworld_rejected_action_inventory_mismatches"] = (
            diagnostics.get("alfworld_rejected_action_inventory_mismatches", 0) + 1
        )


def _normalize_alfworld(
    trajectory: list[dict[str, Any]],
    tokenizer: Any,
    diagnostics: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    held_objects: OrderedDict[str, None] = OrderedDict()
    object_states: dict[str, str] = {}
    inferred_inventory = _format_inventory(held_objects, object_states)
    context_inventory = _row_inventory(trajectory[0])
    _record_inventory_context_diagnostic(
        diagnostics,
        context_inventory=context_inventory,
        inferred_inventory=inferred_inventory,
        rejected_action=False,
    )
    initial_inventory = context_inventory or inferred_inventory
    initial_state = f"{trajectory[0]['anchor_obs']} {initial_inventory}"
    trajectory[0]["anchor_obs"] = initial_state
    states = [{"state": initial_state, "reward": 0.0}]
    actions: list[str] = []

    for row in range(1, len(trajectory)):
        previous = trajectory[row - 1]
        current = trajectory[row]
        action = _decode_action(previous, tokenizer, row - 1)
        observation = str(current["anchor_obs"])
        _update_alfworld_inventory(
            action,
            observation,
            held_objects,
            object_states,
        )
        inferred_inventory = _format_inventory(held_objects, object_states)
        context_inventory = _row_inventory(current)
        _record_inventory_context_diagnostic(
            diagnostics,
            context_inventory=context_inventory,
            inferred_inventory=inferred_inventory,
            rejected_action="Nothing happens" in observation,
        )

        if not bool(current.get("active_masks", True)):
            normalized_state = FAILED_TERMINAL_STATE
        else:
            inventory = context_inventory or inferred_inventory
            normalized_state = f"{observation} {inventory}"
        current["anchor_obs"] = normalized_state
        states.append(
            {
                "state": normalized_state,
                "reward": float(previous.get("rewards", 0.0)),
            }
        )
        actions.append(action)
        if not bool(current.get("active_masks", True)):
            break
    return states, actions


def _webshop_available_actions(row: dict[str, Any]) -> Mapping[str, Any]:
    context = _as_mapping(row.get(STATE_CONTEXT_KEY))
    available = _as_mapping(context.get("available_actions"))
    if available:
        return available
    info = _as_mapping(row.get("infos"))
    return _as_mapping(info.get("available_actions"))


def _update_webshop_attributes(
    action: str,
    state_row: dict[str, Any],
    attributes: OrderedDict[str, None],
) -> None:
    available = _webshop_available_actions(state_row)
    clickables = [str(item) for item in available.get("clickables", [])]
    by_casefold = {item.casefold(): item for item in clickables}

    if bool(available.get("has_search_bar")) or "buy now" not in by_casefold:
        attributes.clear()
        return

    match = _CLICK_ACTION.fullmatch(action)
    if match is None:
        return
    selected = by_casefold.get(match.group(1).strip().casefold())
    if selected is None or selected.casefold() in _WEBSHOP_NON_ATTRIBUTE_ACTIONS:
        return
    attributes.setdefault(selected, None)


def _normalize_webshop(
    trajectory: list[dict[str, Any]], tokenizer: Any
) -> tuple[list[dict[str, Any]], list[str]]:
    states = [{"state": trajectory[0]["anchor_obs"], "reward": 0.0}]
    actions: list[str] = []
    attributes: OrderedDict[str, None] = OrderedDict()

    for row in range(1, len(trajectory)):
        previous = trajectory[row - 1]
        current = trajectory[row]
        action = _decode_action(previous, tokenizer, row - 1)
        # AlphaApollo's package-local collector hook attaches actions available
        # at the current state. RewardFlow-Dev stored equivalent post-step info
        # on the previous row, so keep that layout as an offline fallback.
        context_row = current if _webshop_available_actions(current) else previous
        _update_webshop_attributes(action, context_row, attributes)

        normalized_state = current["anchor_obs"]
        if bool(current.get("active_masks", True)) and attributes:
            normalized_state = (
                f"{normalized_state} clicked attributes: [{', '.join(attributes.keys())}]"
            )
        current["anchor_obs"] = normalized_state
        states.append(
            {
                "state": normalized_state,
                "reward": float(previous.get("rewards", 0.0)),
            }
        )
        actions.append(action)
        if not bool(current.get("active_masks", True)):
            break
    return states, actions


def _normalize_identity(
    trajectory: list[dict[str, Any]], tokenizer: Any
) -> tuple[list[dict[str, Any]], list[str]]:
    states = [{"state": trajectory[0]["anchor_obs"], "reward": 0.0}]
    actions: list[str] = []
    for row in range(1, len(trajectory)):
        previous = trajectory[row - 1]
        current = trajectory[row]
        states.append(
            {
                "state": current["anchor_obs"],
                "reward": float(previous.get("rewards", 0.0)),
            }
        )
        actions.append(_decode_action(previous, tokenizer, row - 1))
        if not bool(current.get("active_masks", True)):
            break
    return states, actions


def _attach_task_outcome(
    trajectory: list[dict[str, Any]],
    states: list[dict[str, Any]],
    actions: list[str],
    environment: str,
    tokenizer: Any,
    task_success: bool,
) -> None:
    """Complete the final transition using an explicit task outcome.

    An inactive rollout row already contains the environment's terminal
    observation. When every environment finishes together (or the rollout
    reaches ``max_steps``), the shared collector stops before creating that
    row. In that case RewardFlow adds a package-local outcome state so the
    final executed action remains represented in the graph. The synthetic
    state is never appended to ``trajectory`` and therefore never becomes a
    PPO training row.
    """

    for state in states:
        state["is_success_terminal"] = False
        state["is_terminal"] = False
        state["is_synthetic_terminal"] = False

    terminal_row = min(len(states), len(trajectory)) - 1
    has_terminal_observation = terminal_row >= 0 and not bool(
        trajectory[terminal_row].get("active_masks", True)
    )
    terminal_label = "You Won!" if environment == "alfworld" else SUCCESS_TERMINAL_STATE

    if has_terminal_observation:
        states[-1]["is_terminal"] = True
        if task_success:
            states[-1]["state"] = terminal_label
            states[-1]["is_success_terminal"] = True
            trajectory[terminal_row]["anchor_obs"] = terminal_label
        return

    # The shared rollout breaks as soon as every environment is done, before it
    # builds a row for terminal next_obs. It also has no following row after a
    # max-step timeout. Add a RewardFlow-local outcome sink so the final
    # executed action and its destination remain in the graph in both cases.
    actions.append(_decode_action(trajectory[-1], tokenizer, len(trajectory) - 1))
    states.append(
        {
            "state": terminal_label if task_success else FAILED_TERMINAL_STATE,
            # A normal destination state carries the reward produced by the
            # action entering it. Preserve the same convention for a synthetic
            # destination; explicit task_success still exclusively controls
            # which nodes seed propagation.
            "reward": float(trajectory[-1].get("rewards", 0.0)),
            "is_success_terminal": bool(task_success),
            "is_terminal": True,
            "is_synthetic_terminal": True,
        }
    )


def normalize_trajectory(
    trajectory: list[dict[str, Any]],
    tokenizer: Any = None,
    *,
    task_success: bool | None = None,
    diagnostics: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Normalize one rollout trajectory and return states, actions, env kind.

    Normalized observations are written back to ``anchor_obs`` so RewardFlow's
    later state-group advantage calculation uses the same canonical state as
    graph construction.
    """

    if not trajectory:
        return [], [], "identity"
    environment = _environment_name(trajectory)
    if environment == "alfworld":
        states, actions = _normalize_alfworld(trajectory, tokenizer, diagnostics)
    elif environment == "webshop":
        states, actions = _normalize_webshop(trajectory, tokenizer)
    else:
        states, actions = _normalize_identity(trajectory, tokenizer)
    if task_success is not None:
        _attach_task_outcome(
            trajectory,
            states,
            actions,
            environment,
            tokenizer,
            bool(task_success),
        )
    return states, actions, environment


def _binary_flag(value: Any, *, field: str, row: int) -> bool:
    item = getattr(value, "item", None)
    if callable(item):
        try:
            value = item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(numeric)
    raise ValueError(f"RewardFlow expects binary {field} at trajectory row {row}; got {value!r}")


def environment_action_validities(
    trajectory: list[dict[str, Any]],
    action_count: int,
) -> list[bool | None]:
    """Return environment-validity flags aligned with normalized actions.

    ``None`` deliberately means legacy/unknown and preserves RewardFlow-Dev's
    graph behavior. Its ``is_action_valid`` combined response-format validity
    with action validity and was used by the token penalty, not by graph
    construction. Only AlphaApollo's split ``is_env_action_valid`` signal is
    precise enough to prune a transition.
    """

    if action_count > len(trajectory):
        raise ValueError(
            "RewardFlow normalized more actions than rollout rows: "
            f"{action_count} > {len(trajectory)}"
        )

    validities: list[bool | None] = []
    for row in range(action_count):
        rollout_row = trajectory[row]
        info = _as_mapping(rollout_row.get("infos"))
        if "is_env_action_valid" in rollout_row:
            value = rollout_row["is_env_action_valid"]
        elif "is_env_action_valid" in info:
            value = info["is_env_action_valid"]
        else:
            validities.append(None)
            continue
        validities.append(_binary_flag(value, field="is_env_action_valid", row=row))
    return validities


def _state_contains(idx_to_state: dict[int, Any], state_idx: int, text: str) -> bool:
    state = idx_to_state[state_idx]
    if isinstance(state, list):
        return any(text in str(candidate) for candidate in state)
    return text in str(state)


def clean_transition_sequence(
    transitions: list[Transition],
    idx_to_state: dict[int, Any],
    environment: str,
) -> list[Transition]:
    """Apply RewardFlow-Dev's environment-specific graph cleanup."""

    if environment != "alfworld":
        return [transition for transition in transitions if transition[0] != transition[2]]

    cleaned: list[Transition] = []
    pending_source: int | None = None
    for transition in transitions:
        src, action, dst, from_reward, to_reward = transition
        effective_source = pending_source if pending_source is not None else src
        normalized_action = action.strip().casefold()
        ignored = (
            normalized_action in {"inventory", "look"}
            or "examine" in normalized_action
            or _state_contains(idx_to_state, dst, "Nothing happens")
            or effective_source == dst
        )
        if ignored:
            if pending_source is None:
                pending_source = src
            continue

        cleaned.append((effective_source, action, dst, from_reward, to_reward))
        pending_source = None
    return cleaned
