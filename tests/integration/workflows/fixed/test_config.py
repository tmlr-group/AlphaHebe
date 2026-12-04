"""Configuration contracts, including malformed/ignored declarations before effects."""

from copy import deepcopy

import pytest
import yaml

from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.workflows.fixed import (
    PipelineConfigError,
    load_pipeline_config,
    parse_pipeline_config,
)


def recipe():
    return {
        "schema": "alphahebe.pipeline.v1",
        "run": {"id": "packing", "output": "results"},
        "models": {
            "optimizer": {
                "provider": "test",
                "model": "optimizer-v1",
                "api_key_env": "OPTIMIZER_KEY",
            }
        },
        "task": {"adapter": "circle_packing", "objective": "maximize radii"},
        "candidate": {"kind": "source", "options": {"source_root": "solver"}},
    }


def test_load_resolves_only_declared_paths_without_runtime_effects(tmp_path, monkeypatch):
    data = recipe()
    data["models"]["optimizer"].update(node="runtime/node", sdk_path="runtime/sdk")
    data["task"]["options"] = {"loader": "unimportable.module:run", "dataset": "data.jsonl"}
    source = tmp_path / "pipeline.yaml"
    source.write_text(yaml.safe_dump(data))
    monkeypatch.delenv("OPTIMIZER_KEY", raising=False)
    config = load_pipeline_config(source)
    assert config.base_dir == tmp_path
    assert config.run["output"] == str(tmp_path / "results")
    assert config.optimizer_config.sdk_path == tmp_path / "runtime/sdk"
    assert config.optimizer_config.node == str(tmp_path / "runtime/node")
    assert config.task["options"]["dataset"] == "data.jsonl"
    assert not (tmp_path / "results").exists()
    assert isinstance(config.optimizer_config, PiOptimizerConfig)


def test_optimizer_and_target_model_are_independently_named(tmp_path):
    data = recipe()
    data["models"]["target"] = {
        "provider": "openai-codex",
        "model": "gpt-5.6-terra",
        "backend": "pi",
        "options": {"codex_auth_file": "private/auth.json", "thinking_level": "medium"},
    }
    data["models"]["optimizer"] = {
        "provider": "openai-codex",
        "model": "gpt-5.6-terra",
        "codex_auth_file": "private/auth.json",
        "thinking_level": "high",
    }
    config = parse_pipeline_config(data, base_dir=tmp_path)
    assert config.optimizer_config.thinking_level == "high"
    assert config.models["target"]["options"]["thinking_level"] == "medium"
    assert config.models["target"]["options"]["codex_auth_file"] == str(
        tmp_path / "private/auth.json"
    )
    assert not (tmp_path / "private").exists()


def test_identity_is_immutable_and_resume_is_operational(tmp_path):
    data = recipe()
    config = parse_pipeline_config(data, base_dir=tmp_path)
    data["models"]["optimizer"]["model"] = "mutated"
    projected = config.data
    projected["run"]["id"] = "mutated"
    resumed = recipe()
    resumed["run"]["resume"] = True
    assert config.identity == parse_pipeline_config(resumed, base_dir=tmp_path).identity
    assert config.run["id"] == "packing"
    assert config.models["optimizer"]["model"] == "optimizer-v1"


@pytest.mark.parametrize(
    "block,key",
    [
        (None, "modles"),
        ("run", "sead"),
        ("task", "datasets"),
        ("candidate", "mutable_files"),
        ("execution", "worker"),
        ("search", "iteration"),
        ("acceptance", "validation"),
    ],
)
def test_unknown_public_fields_rejected(block, key):
    data = recipe()
    target = data if block is None else data.setdefault(block, {})
    target[key] = "ignored"
    with pytest.raises(PipelineConfigError, match="Unknown"):
        parse_pipeline_config(data)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"models": {"optimizer": {"provider": "test", "api_key_env": "KEY"}}}, "model"),
        ({"execution": {"workers": True}}, "workers"),
        ({"execution": {"timeout_seconds": float("inf")}}, "finite JSON"),
        ({"search": {"iterations": 0}}, "iterations"),
        (
            {"search": {"revision": {"strategy": "feedback-only", "max_revisions": 1}}},
            "feedback-only",
        ),
        ({"search": {"scoring": {"quality_direction": "up"}}}, "quality_direction"),
        ({"search": {"scoring": {"quality_bounds": [2, 1]}}}, "endpoints"),
        ({"search": {"scoring": {"repair_weight": 1}}}, "quality_bounds"),
        ({"search": {"scoring": {"extra_mode": "accuracy"}}}, "extra_size"),
        ({"search": {"scoring": {"quality_weight": 0}}}, "positive finite sum"),
        ({"candidate": {"kind": "model"}}, "initial_checkpoint"),
    ],
)
def test_invalid_contracts_fail_before_composition(change, match):
    data = recipe()
    data.update(change)
    with pytest.raises(PipelineConfigError, match=match):
        parse_pipeline_config(data)


def test_credentials_are_never_read_or_serialized(monkeypatch):
    monkeypatch.setenv("OPTIMIZER_KEY", "do-not-serialize-this-secret")
    config = parse_pipeline_config(recipe())
    assert "do-not-serialize" not in str(config.identity)
    assert config.models["optimizer"]["api_key_env"] == "OPTIMIZER_KEY"
    for block in ("models", "task", "execution"):
        data = recipe()
        data.setdefault(block, {})["options"] = {"nested": {"api_key": "raw-secret"}}
        with pytest.raises(PipelineConfigError, match="credential value"):
            parse_pipeline_config(data)


def test_duplicate_yaml_keys_rejected(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text("schema: alphahebe.pipeline.v1\nrun:\n  id: first\n  id: second\n")
    with pytest.raises(PipelineConfigError, match="Duplicate.*id"):
        load_pipeline_config(path)


@pytest.mark.parametrize(
    "target,match",
    [
        ({"provider": "test"}, "model"),
        ({"provider": "test", "model": "target", "thinking_level": "high"}, "Unknown"),
        ({"provider": "test", "model": "target", "options": {"model": "override"}}, "duplicates"),
        (
            {"provider": "test", "model": "target", "base_url": "https://user:secret@example.test"},
            "credentials",
        ),
        ({"provider": "test", "model": "target", "api_key_env": "NOT-A-VAR"}, "environment"),
    ],
)
def test_target_binding_cannot_be_silently_overridden(target, match):
    data = recipe()
    data["models"]["target"] = target
    with pytest.raises(PipelineConfigError, match=match):
        parse_pipeline_config(data)


def test_model_checkpoint_descriptor_paths_are_declared(tmp_path):
    data = recipe()
    data["candidate"] = {"kind": "model"}
    data["search"] = {"method": "model"}
    data["models"].update(
        target={"provider": "local", "model": "test", "backend": "checkpoint"},
        initial_checkpoint={"manifest": "checkpoints/manifest.json"},
    )
    config = parse_pipeline_config(data, base_dir=tmp_path)
    assert config.models["initial_checkpoint"] == {
        "manifest": str(tmp_path / "checkpoints/manifest.json")
    }
    broken = deepcopy(data)
    broken["models"]["initial_checkpoint"]["directory"] = "weights"
    with pytest.raises(PipelineConfigError, match="exactly one"):
        parse_pipeline_config(broken)


def test_config_handles_single_task_raw_minimization_and_composite_classification():
    single = recipe()
    single["search"] = {"scoring": {"quality_direction": "minimize"}, "batches": {"extra_size": 0}}
    assert parse_pipeline_config(single).search["scoring"]["quality_bounds"] is None
    composite = recipe()
    composite["search"] = {
        "iterations": 5,
        "revision": {"strategy": "sequential-repair", "max_revisions": 10},
        "batches": {"reflection_size": 12, "extra_size": 12, "use_merge": False},
        "scoring": {
            "quality_bounds": [0, 1],
            "quality_weight": 1,
            "repair_weight": 1,
            "extra_weight": 1,
            "extra_mode": "accuracy",
        },
    }
    parsed = parse_pipeline_config(composite)
    assert parsed.search["revision"]["max_revisions"] == 10
    assert parsed.search["scoring"]["extra_mode"] == "accuracy"


def test_model_method_is_exclusive_to_model_candidates():
    data = recipe()
    data["search"] = {"method": "model"}
    with pytest.raises(PipelineConfigError, match="exclusively"):
        parse_pipeline_config(data)


@pytest.mark.parametrize(
    "key",
    [
        "apiKey",
        "api_key",
        "client_secret",
        "authorization",
        "x-api-key",
        "cookie",
        "password",
        "access_token",
        "refresh_token",
    ],
)
def test_opaque_binding_options_cannot_serialize_inline_credentials(key):
    data = recipe()
    data["task"]["options"] = {"loader": {"kwargs": {"headers": {key: "inline-secret-value"}}}}
    with pytest.raises(PipelineConfigError, match="credential value") as error:
        parse_pipeline_config(data)
    assert "inline-secret-value" not in str(error.value)


def test_environment_and_auth_file_references_remain_declarative():
    data = recipe()
    data["task"]["options"] = {
        "loader": {
            "kwargs": {
                "api_key_env": "LOADER_KEY",
                "client_secret_env": "CLIENT_SECRET_ENV",
                "auth_file": "private/auth.json",
            }
        }
    }
    config = parse_pipeline_config(data)
    assert config.task["options"]["loader"]["kwargs"]["api_key_env"] == "LOADER_KEY"
    assert config.task["options"]["loader"]["kwargs"]["auth_file"] == "private/auth.json"


def test_cli_validate_refuses_opaque_secret_without_echoing_it(tmp_path):
    import subprocess
    import sys

    data = recipe()
    data["execution"] = {"options": {"executor": {"kwargs": {"apiKey": "opaque-secret-value"}}}}
    source = tmp_path / "secret.yaml"
    source.write_text(yaml.safe_dump(data))
    result = subprocess.run(
        [sys.executable, "-m", "alphacore_cli.improvement.pipeline", str(source), "--validate"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode != 0
    assert "credential value" in result.stderr
    assert "opaque-secret-value" not in result.stdout + result.stderr
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("key", ["credential_env", "scorer_credential_env"])
def test_diana_credential_maps_serialize_only_environment_references(key, monkeypatch):
    monkeypatch.setenv("TARGET_API_KEY", "private-target-secret")
    data = recipe()
    data["task"] = {
        "adapter": "diana",
        "objective": "Authorized evaluation",
        "options": {
            "splits": {"train": {"case": {"envelope": {key: {"api_key": "TARGET_API_KEY"}}}}},
        },
    }
    config = parse_pipeline_config(data)
    assert "private-target-secret" not in str(config.identity)
    assert config.task["options"]["splits"]["train"]["case"]["envelope"][key] == {
        "api_key": "TARGET_API_KEY",
    }


@pytest.mark.parametrize("key", ["credential_env", "scorer_credential_env"])
@pytest.mark.parametrize("value", ["raw-secret-value", "", None, 12, {}, ["KEY"]])
def test_declared_credential_maps_require_environment_names(key, value):
    data = recipe()
    data["task"]["options"] = {"envelope": {key: {"api_key": value}}}
    with pytest.raises(PipelineConfigError, match="environment variable names"):
        parse_pipeline_config(data)


@pytest.mark.parametrize("role", ["optimizer", "target"])
def test_model_endpoint_refuses_password_with_empty_username(role):
    data = recipe()
    if role == "target":
        data["models"][role] = {"provider": "test", "model": "target"}
    data["models"][role]["base_url"] = "http://:inline-url-secret@localhost"
    with pytest.raises(PipelineConfigError, match="without credentials") as error:
        parse_pipeline_config(data)
    assert "inline-url-secret" not in str(error.value)
