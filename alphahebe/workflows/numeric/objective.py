"""An explicit ordinary numeric objective, with no evaluation-provider dependency."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig
from alphahebe.workflows.fixed.config import PipelineConfig, parse_pipeline_config


def configuration_adapter(repository, run_id):
    """The declared numeric mutation is the single config.x slot."""
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "x"))}))
    return ConfigurationArtifactAdapter(repository, run_id, policy=policy, method_id="numeric")


def setup(repository, run_id, initial_x=0):
    if type(initial_x) not in (int, float) or not math.isfinite(initial_x):
        raise ValueError("initial_x must be finite")
    adapter = configuration_adapter(repository, run_id)
    return {
        "candidate_kind": "configuration",
        "incumbent": {"name": "numeric-demo", "version": "1", "config": {"x": initial_x}},
        "artifact_adapter": ConfigurationFileAdapter(adapter, adapter.validate_artifact),
    }


def dataset():
    return [{"task_id": "objective", "public_input": {"target": 2}}]


def executor():
    def execute(candidate, public_input, *, execution_id, timeout_s):
        x = candidate["config"]["x"]
        return {
            "score": 10 + (x - public_input["target"]) ** 2,
            "evidence": {"result": {"x": x}, "execution_id": execution_id},
        }

    return execute


def promotion(result, scoring):
    if scoring["quality_direction"] != "minimize":
        raise ValueError("numeric objective requires minimization")
    x = result.candidate_config["config"]["x"]
    return {
        "status": "passed" if x == 2 else "rejected",
        "objective": "repeat-objective",
        "score": 10 + (x - 2) ** 2,
    }


def fixed_recipe(
    optimizer: PiOptimizerConfig | ChatOptimizerConfig,
    *,
    output: Path,
    run_id: str,
    initial_x=0,
    seed=0,
) -> PipelineConfig:
    """Bind the admitted local-only profile; this is not a general trainer launcher."""
    if not isinstance(optimizer, PiOptimizerConfig | ChatOptimizerConfig):
        raise TypeError("optimizer must be PiOptimizerConfig or ChatOptimizerConfig")
    if (
        not optimizer.base_url
        or urlsplit(optimizer.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}
        or isinstance(optimizer, PiOptimizerConfig)
        and (optimizer.codex_auth_file is not None or optimizer.http_proxy is not None)
    ):
        raise ValueError("numeric jobs require an explicit local model endpoint")
    if isinstance(optimizer, PiOptimizerConfig) and optimizer.isolate_process_group:
        raise ValueError("numeric job Pi process must share its owned execution group")
    if optimizer.timeout_seconds is None or optimizer.timeout_seconds > 600:
        raise ValueError("numeric job optimizer timeout must be bounded by 600 seconds")
    if type(initial_x) not in (int, float) or not math.isfinite(initial_x):
        raise ValueError("initial_x must be finite")
    model = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(optimizer).items()
    }
    module = "alphahebe.workflows.numeric.objective:"
    return parse_pipeline_config(
        {
            "schema": "alphahebe.pipeline.v1",
            "run": {"id": run_id, "output": str(output), "seed": seed},
            "models": {"optimizer": model},
            "task": {
                "adapter": "workflow",
                "objective": (
                    "Minimize the raw numeric objective by editing config.x; measure each revision."
                ),
                "options": {"dataset": {"factory": module + "dataset"}},
            },
            "candidate": {
                "kind": "configuration",
                "options": {
                    "factory": {
                        "factory": module + "setup",
                        "inject": {"repository": "repository", "run_id": "run_id"},
                        "kwargs": {"initial_x": initial_x},
                    }
                },
            },
            "execution": {
                "repeats": 1,
                "workers": 1,
                "timeout_seconds": 30,
                "options": {"executor": {"factory": module + "executor"}},
            },
            "search": {
                "controller_session_rollover": isinstance(optimizer, ChatOptimizerConfig),
                "iterations": 1,
                "max_trials": 6,
                "max_tool_calls": 64,
                "revision": {"strategy": "sequential-repair", "max_revisions": 2},
                "scoring": {"quality_direction": "minimize"},
                "batches": {"reflection_size": 1},
            },
            "acceptance": {
                "promotion": "independent",
                "options": {
                    "promotion": {
                        "factory": module + "promotion",
                        "inject": {"result": "result", "scoring": "scoring"},
                    }
                },
            },
            "strategies": {
                "diagnosis": {"component_targets": True, "evidence_page_size": None},
                "mutation": {
                    "component_selection": "all",
                    "rotate_cursor": True,
                    "instructions": "",
                },
                "acceptance": {"output_checks": True, "extra_size": 0},
                "search": {
                    "parent_selection": "agent",
                    "batch_sampling": "seeded-shuffle",
                    "frontier_reduction": False,
                    "admission": "exploration",
                    "merge": False,
                },
                "choices": [{"id": "agent"}],
            },
        },
        base_dir=output.parent,
    )
