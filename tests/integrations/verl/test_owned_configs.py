"""Native recipes resolve from the installed Hebe resource package."""

from importlib.resources import files

import pytest


@pytest.mark.parametrize("recipe", ["sft", "grpo"])
def test_native_recipe_uses_caller_model_identity_and_pinned_engine_defaults(recipe):
    hydra = pytest.importorskip("hydra")
    pytest.importorskip("verl")

    with hydra.initialize_config_module(
        config_module="alphahebe.integrations.verl.configs", version_base=None
    ):
        config = hydra.compose(config_name=recipe)
    model = config.model if recipe == "sft" else config.actor_rollout_ref.model
    assert model.path is None
    resource = files("alphahebe.integrations.verl.configs").joinpath(f"{recipe}.yaml")
    source = resource.read_text()
    assert "pkg://verl.trainer.config" in source
    assert "alphaapollo" not in source
    if recipe == "sft":
        assert config.data.train_files is None
        assert config.data.custom_cls.path is None
        assert config.data.truncation == "error"
    else:
        assert config.algorithm.adv_estimator == "grpo"
        assert config.actor_rollout_ref.rollout.n == 1
        assert config.trainer.val_before_train is False
        assert config.trainer.n_gpus_per_node is None
