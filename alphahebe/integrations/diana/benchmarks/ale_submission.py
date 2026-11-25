"""Pair standalone Pi file capture with the official ALE submission source."""

from collections.abc import Mapping
from typing import Any

_SOURCE_FILE = "solution.cpp"


def _workspace_settings(configuration, *, agent_name, agent_config):
    if (
        agent_name != "pi"
        or configuration.get("benchmark_name") != "ale_bench"
        or configuration.get("scorer_name") != "ale_bench"
        or configuration.get("ale_feedback") is not None
    ):
        return None
    settings = configuration.get("scorer_config", {})
    captures_file = "workspace_output_file" in agent_config
    if not isinstance(settings, Mapping):
        if captures_file:
            raise ValueError("ALE-Bench requires a mapping scorer_config")
        return None
    source = settings.get("submission_source")
    # Diana's initial file-capable scorer also treated per-case reporting as
    # an implicit workspace source. Do not allow that default without capture.
    scores_file = source == "workspace" or (
        "submission_source" not in settings and settings.get("record_case_results") is True
    )
    if not captures_file and not scores_file:
        return None
    if agent_config.get("workspace_output_file") != _SOURCE_FILE:
        raise ValueError(
            f"Standalone Pi ALE workspace judging requires workspace_output_file: {_SOURCE_FILE}"
        )
    if "submission_source" in settings and source != "workspace":
        raise ValueError(
            f"Pi workspace_output_file: {_SOURCE_FILE} requires "
            "ALE scorer_config.submission_source: workspace"
        )
    if settings.get("execution_profile", "docker") != "docker":
        raise ValueError("ALE workspace submission requires the Docker judge profile")
    return settings


def bind_pi_ale_workspace(
    configuration: Mapping[str, Any], *, agent_name: str, agent_config: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Bind the submission source before constructing an evaluation identity."""
    settings = _workspace_settings(configuration, agent_name=agent_name, agent_config=agent_config)
    if settings is None or "submission_source" in settings:
        return configuration
    return {**configuration, "scorer_config": {**settings, "submission_source": "workspace"}}


def require_bound_pi_ale_workspace(configuration: Mapping[str, Any], agent: Mapping) -> bool:
    """Check frozen inputs without changing their evaluator digest."""
    settings = _workspace_settings(
        configuration, agent_name=agent["name"], agent_config=agent["config"]
    )
    if settings is None:
        return False
    if "submission_source" not in settings:
        raise ValueError(
            "Set ALE scorer_config.submission_source: workspace before constructing "
            "the evaluation envelope for Pi workspace_output_file"
        )
    return True
