"""Select the study's local-login bridge or an explicitly requested API route."""

import json
import os
from pathlib import Path


def proposer_config():
    kind = os.environ.get("PROPOSER_KIND", "codex_remote")
    if kind == "codex_remote":
        path = os.environ.get("CODEX_BRIDGE_CONFIG_JSON")
        if not path:
            raise ValueError(
                "Set CODEX_BRIDGE_CONFIG_JSON to the frozen local Codex bridge descriptor"
            )
        value = json.loads(Path(path).read_text())
        expected = {
            "kind": "codex_remote",
            "model": "gpt-6.1-terra",
            "reasoning_effort": "medium",
            "max_model_calls": 20,
            "output_tokens": 32768,
            "output_budget_policy": "observe_then_reject",
        }
        if any(value.get(k) != v for k, v in expected.items()):
            raise ValueError("Bridge descriptor differs from the formal proposer profile")
        return value
    if kind != "codex":
        raise ValueError("Study launchers require codex_remote, or explicit codex API mode")
    return {
        "kind": "codex",
        "model": "gpt-6.1-terra",
        "reasoning_effort": "medium",
        "base_url": os.environ["PROPOSER_BASE_URL"],
        "api_key_env": "PROPOSER_API_KEY",
        "max_model_calls": 20,
        "output_tokens": 32768,
    }
