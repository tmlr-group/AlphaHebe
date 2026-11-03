"""Preserve complete Hydra training semantics across the ownership move."""

from pathlib import Path

import pytest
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
