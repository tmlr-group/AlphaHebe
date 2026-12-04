"""Literal-only prompt-hook surfaces, unwrapping, and compatible multi-hook merging.

All candidate Python surfaces are parsed via AST literal evaluation only; candidate code
is never executed.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping

PROMPT_HOOKS: tuple[str, ...] = (
    "build_system_prompt",
    "build_bootstrap_instruction",
    "build_execution_instruction",
    "build_verification_instruction",
    "build_failure_recovery_instruction",
)

PROMPT_HOOK_ALIASES: dict[str, str] = {
    "system_prompt": "build_system_prompt",
    "build_system_prompt": "build_system_prompt",
    "bootstrap_instruction": "build_bootstrap_instruction",
    "build_bootstrap_instruction": "build_bootstrap_instruction",
    "execution_instruction": "build_execution_instruction",
    "build_execution_instruction": "build_execution_instruction",
    "verification_instruction": "build_verification_instruction",
    "build_verification_instruction": "build_verification_instruction",
    "failure_recovery_instruction": "build_failure_recovery_instruction",
    "build_failure_recovery_instruction": "build_failure_recovery_instruction",
}

_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")


def initial_hook_state(baseline_system_prompt: str) -> dict[str, str]:
    """Initialize baseline H0 with exact baseline text in build_system_prompt."""
    if not isinstance(baseline_system_prompt, str) or not baseline_system_prompt.strip():
        raise ValueError("baseline_system_prompt must be nonempty text")
    state = {hook: "" for hook in PROMPT_HOOKS}
    state["build_system_prompt"] = baseline_system_prompt.strip()
    return state


def compile_hook_state(hooks: Mapping[str, str]) -> str:
    """Deterministically compile non-empty prompt hooks into a single system prompt.

    For baseline H0 (where only build_system_prompt is non-empty), the compiled output is
    byte-for-byte identical to the baseline prompt text.
    """
    parts = [str(hooks.get(hook, "") or "").strip() for hook in PROMPT_HOOKS]
    compiled = "\n\n".join(part for part in parts if part)
    if not compiled:
        raise ValueError("Compiled prompt hooks cannot be empty")
    return compiled


def render_hook_surface_python(
    hooks: Mapping[str, str], *, allowed_hooks: tuple[str, ...] = PROMPT_HOOKS
) -> str:
    """Render selected prompt hooks as literal-return Python functions for upstream hooks.py."""
    blocks = [
        f"def {hook}() -> str:\n    return {str(hooks.get(hook, '') or '')!r}\n"
        for hook in allowed_hooks
    ]
    return "\n".join(blocks)


def extract_hook_state_from_python(
    source: str, *, allowed_hooks: tuple[str, ...] = PROMPT_HOOKS
) -> dict[str, str]:
    """Parse literal-return prompt hooks via AST without executing candidate code."""
    tree = ast.parse(source)
    found: dict[str, str] = {}
    allowed_set = set(allowed_hooks)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in allowed_set:
            raise ValueError(f"Unsupported top-level node in prompt surface: {type(node).__name__}")
        if node.decorator_list or len(node.body) != 1 or not isinstance(node.body[0], ast.Return):
            raise ValueError(f"Hook {node.name} must remain a single literal-return function")
        if node.body[0].value is None:
            raise ValueError(f"Hook {node.name} must return a string literal")
        try:
            value = ast.literal_eval(node.body[0].value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Hook {node.name} must return a string literal") from exc
        if not isinstance(value, str):
            raise ValueError(f"Hook {node.name} must return a string literal")
        stripped = value.lstrip()
        if any(stripped.startswith(f"def {hook}(") for hook in PROMPT_HOOKS):
            raise ValueError(f"Hook {node.name} remained double-wrapped in Python def")
        found[node.name] = value
    missing = [hook for hook in allowed_hooks if hook not in found]
    if missing:
        raise ValueError(f"Prompt surface missing hooks: {missing}")
    return found


def unwrap_nested_prompt_hooks(response_text: str) -> str:
    """Normalize proposer JSON responses that nest `def build_<hook>(): return '...'`.

    Upstream Self-Harness hooks.py wraps candidate_values[hook] into a Python function
    definition. When a proposer mimics the editable surface source and puts Python function
    code directly inside the JSON string value, hooks.py would otherwise double-wrap it and
    forward Python source text to the target agent as a prompt.
    """
    text = response_text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT_RE.search(text)
        if match is None:
            return response_text
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return response_text
    if not isinstance(payload, dict) or not isinstance(payload.get("proposals"), list):
        return response_text
    changed = False
    for item in payload["proposals"]:
        if not isinstance(item, dict):
            continue
        cvals = item.get("candidate_values")
        if not isinstance(cvals, dict) or len(cvals) != 1:
            continue
        raw_key, val = next(iter(cvals.items()))
        norm_key = str(raw_key).strip().lower().removesuffix("()")
        norm_key = norm_key.rsplit("/", 1)[-1].rsplit(":", 1)[-1].rsplit(".", 1)[-1]
        if PROMPT_HOOK_ALIASES.get(norm_key) is None or not isinstance(val, str):
            continue
        stripped = val.strip()
        if not any(stripped.startswith(f"def {hook}(") for hook in PROMPT_HOOKS):
            continue
        try:
            tree = ast.parse(stripped)
            if (
                len(tree.body) == 1
                and isinstance(tree.body[0], ast.FunctionDef)
                and tree.body[0].name in PROMPT_HOOKS
                and len(tree.body[0].body) == 1
                and isinstance(tree.body[0].body[0], ast.Return)
                and tree.body[0].body[0].value is not None
                and not tree.body[0].decorator_list
            ):
                inner = ast.literal_eval(tree.body[0].body[0].value)
                if isinstance(inner, str):
                    cvals[raw_key] = inner
                    changed = True
        except (SyntaxError, ValueError):
            continue
    return json.dumps(payload, ensure_ascii=False) if changed else response_text


def changed_hooks_between(
    parent_hooks: Mapping[str, str], child_hooks: Mapping[str, str]
) -> list[str]:
    return [
        hook for hook in PROMPT_HOOKS if child_hooks.get(hook, "") != parent_hooks.get(hook, "")
    ]


def merge_compatible_hooks(
    parent_hooks: Mapping[str, str],
    ranked_accepted: list[tuple[tuple[float, ...], Mapping[str, str], str]],
) -> tuple[dict[str, str], list[str]] | None:
    """Merge accepted candidates that modify disjoint prompt hooks.

    Candidates are applied in descending rank order so stronger accepted candidates claim
    their hook first. Returns ``(merged_hooks, included_labels)`` when at least two
    candidates with disjoint hooks combine cleanly, otherwise ``None``.
    """
    if len(ranked_accepted) < 2:
        return None
    merged = {hook: str(parent_hooks.get(hook, "") or "") for hook in PROMPT_HOOKS}
    claimed_hooks: set[str] = set()
    included_labels: list[str] = []
    for _rank, cand_hooks, label in sorted(ranked_accepted, key=lambda item: item[0], reverse=True):
        diff = changed_hooks_between(parent_hooks, cand_hooks)
        if not diff or any(hook in claimed_hooks for hook in diff):
            continue
        for hook in diff:
            merged[hook] = str(cand_hooks.get(hook, "") or "")
            claimed_hooks.add(hook)
        included_labels.append(label)
    if len(included_labels) < 2:
        return None
    return merged, included_labels
