"""Preserve complete Hydra training semantics across the ownership move."""

import json
import subprocess
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

import pytest

if find_spec("hydra") is None:
    pytest.skip("Optional integration requires hydra", allow_module_level=True)
from hydra import compose, initialize_config_dir, initialize_config_module
from omegaconf import OmegaConf


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        [
            "env.rollout.n=3",
            "data.train_batch_size=12",
            "alphaapollo.invalid_action_penalty_coef=0.25",
        ],
    ],
)
def test_native_configuration_preserves_legacy_defaults_and_overrides(monkeypatch, overrides):
    for name, value in {
        "AA_MODEL_PATH": "/models/local-fixture",
        "AA_TRAIN_FILES": "/data/train.parquet",
        "AA_VAL_FILES": "/data/validation.parquet",
    }.items():
        monkeypatch.setenv(name, value)
    legacy = Path(__file__).parent / "fixtures" / "legacy_configs"
    if find_spec("verl") is None:
        # Read the exact config resources without importing an unsupported trainer.
        root = Path(__file__).resolve().parents[3]
        source = root / "third_party" / "verl"
        if not (source / "verl/trainer/config").is_dir():
            pytest.skip("Initialize the exact pinned third_party/verl config resources")
        pin = json.loads(files("alphahebe.backends.verl").joinpath("pin.json").read_text())["verl"]
        assert (
            subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
            ).strip()
            == pin
        )
        config_path = (source / "verl/trainer/config").as_uri()
        overrides = [*overrides, f"hydra.searchpath=[{config_path}]"]
    with initialize_config_dir(config_dir=str(legacy), version_base=None):
        expected = OmegaConf.to_container(
            compose(config_name="ppo_trainer_sokoban", overrides=overrides), resolve=True
        )
    with initialize_config_module(
        config_module="alphahebe.integrations.apollo.on_policy.configs", version_base=None
    ):
        actual = OmegaConf.to_container(
            compose(config_name="ppo_trainer_sokoban", overrides=overrides), resolve=True
        )
    assert actual == expected
    assert actual["actor_rollout_ref"]["model"]["path"] == "/models/local-fixture"
    assert actual["data"]["train_files"] == "/data/train.parquet"
    assert actual["data"]["val_files"] == "/data/validation.parquet"
