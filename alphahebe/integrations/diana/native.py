"""Load Diana's optional, versioned native-harness operations."""

from __future__ import annotations


def native_harness():
    """Refuse an incompatible provider before native operations have side effects."""
    try:
        from alphadiana.harness import native
    except ImportError as error:
        raise RuntimeError(
            "Install the approved alphahebe[diana] package combination for native harnesses"
        ) from error
    if getattr(native, "NATIVE_HARNESS_API_VERSION", None) != 1:
        raise RuntimeError("AlphaHebe requires Diana native-harness API version 1")
    return native


def validate_target_config(agent: dict) -> None:
    """Preflight supported native targets through the provider's public contract.

    This can inspect local paths and probe host process ownership, but never
    dispatches target/model work.
    """
    if agent["name"] in {"pi", "deepseek_harness"}:
        native_harness().validate_config(agent["config"], harness=agent["name"])
    elif agent["name"] == "opencode":
        try:
            from alphadiana.harness import opencode
        except ImportError as error:
            raise RuntimeError(
                "Install the approved Diana OpenCode configuration provider"
            ) from error
        if getattr(opencode, "OPENCODE_CONFIG_API_VERSION", None) != 1:
            raise RuntimeError("AlphaHebe requires Diana OpenCode configuration API version 1")
        opencode.validate_config(agent["config"])
