"""Offline controls reach the native recipe, with pair/cache constraints preflighted."""

import json
from types import SimpleNamespace

import pytest

from alphahebe.workflows.baselines.offline import dpo_configuration


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"micro_batch_size": 1}, "flattened"),
        ({"micro_batch_size": 6, "train_batch_size": 2}, "flattened"),
        ({"micro_batch_size": True}, "positive integer"),
        ({"beta": float("nan")}, "positive and finite"),
        ({"learning_rate": False}, "positive and finite"),
        ({"label_smoothing": 0.6}, "label_smoothing"),
        ({"reference_free": "false"}, "boolean"),
        ({"max_length": 0}, "positive integer"),
        ({"num_workers": -1}, "non-negative"),
        ({"seed": 2**32}, "smaller than"),
        ({"truncation": "truncate"}, "truncation"),
        ({"chosen_key": "prompt"}, "distinct"),
        ({"save_freq": 0}, "save_freq"),
        ({"max_checkpoints": 0}, "max_checkpoints"),
        ({"top_p": 0.8}, "Unsupported offline DPO"),
        ({"apply_chat_template_kwargs": {"tokenize": False}}, "DPO owns tokenize"),
        ({"apply_chat_template_kwargs": []}, "must be a mapping"),
        ({"apply_chat_template_kwargs": {"temperature": float("nan")}}, "finite JSON"),
    ],
)
def test_invalid_controls_fail_before_opening_data(settings, message, tmp_path):
    plan = SimpleNamespace(training=settings, target={})
    with pytest.raises(ValueError, match=message):
        dpo_configuration(plan, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.fixture
def cached_preferences(tmp_path):
    pytest.importorskip("verl")
    import pandas as pd

    from alphahebe.optimization.methods.model.dpo.data import (
        build_reference_metadata,
        reference_metadata_path,
    )

    class Tokenizer:
        chat_template = "fixture-template"
        vocab_size = 3
        bos_token_id = 0
        eos_token_id = 1
        pad_token_id = 2

        def get_vocab(self):
            return {"bos": 0, "eos": 1, "pad": 2}

    source = tmp_path / "preferences.parquet"
    cache = tmp_path / "reference.parquet"
    frame = pd.DataFrame({"question": ["one", "two"], "good": ["a", "b"], "bad": ["c", "d"]})
    frame.to_parquet(source)
    frame["ref_logprob_chosen"] = [-1.0, -2.0]
    frame["ref_logprob_rejected"] = [-3.0, -4.0]
    frame.to_parquet(cache)
    metadata = build_reference_metadata(
        frame,
        tokenizer=Tokenizer(),
        reference_model_path="fixture/reference",
        reference_model_revision="a" * 40,
        max_length=64,
        truncation="left",
        prompt_key="question",
        chosen_key="good",
        rejected_key="bad",
        apply_chat_template_kwargs={"enable_thinking": False},
    )
    reference_metadata_path(cache).write_text(json.dumps(metadata))
    return {
        "preference_data": str(source),
        "reference_cache": str(cache),
        "reference_model": "fixture/reference",
        "reference_revision": "a" * 40,
        "checkpoint": str(tmp_path / "policy"),
        "train_batch_size": 2,
        "total_epochs": 2,
        "micro_batch_size": 4,
        "max_length": 64,
        "truncation": "left",
        "prompt_key": "question",
        "chosen_key": "good",
        "rejected_key": "bad",
        "apply_chat_template_kwargs": {"enable_thinking": False},
    }


def test_controls_reach_actual_native_config(cached_preferences, tmp_path):
    from alphahebe.backends.verl.offline.dpo import _validate_config_objective
    from alphahebe.workflows.baselines.dispatch import prepare_plan
    from alphahebe.workflows.baselines.unified import compile_config

    plan = compile_config(
        {
            "schema": "alphahebe.baseline-unified.v1",
            "method": "dpo",
            "mode": "training",
            "artifact": {"kind": "model"},
            "training": {
                **cached_preferences,
                "label_smoothing": 0.25,
                "reference_free": True,
                "beta": 0.7,
                "total_steps": 3,
                "total_epochs": 4,
                "num_workers": 2,
                "save_freq": "after_each_epoch",
                "max_checkpoints": 2,
                "seed": 179,
            },
        }
    )
    route, config = prepare_plan(plan, tmp_path / "output")
    assert route == "dpo"
    _validate_config_objective(config)
    assert config.alphahebe.dpo.label_smoothing == 0.25
    assert config.alphahebe.dpo.reference_free is True
    assert config.alphahebe.dpo.beta == 0.7
    assert config.data.train_batch_size == 2
    assert config.data.micro_batch_size_per_gpu == 4
    assert config.data.max_length == 64
    assert config.data.truncation == "left"
    assert config.data.prompt_key == "question"
    assert config.data.chosen_key == "good"
    assert config.data.rejected_key == "bad"
    assert dict(config.data.apply_chat_template_kwargs) == {"enable_thinking": False}
    assert config.data.num_workers == 2
    assert config.trainer.total_training_steps == 3
    assert config.trainer.total_epochs == 4
    assert config.trainer.save_freq == "after_each_epoch"
    assert config.trainer.max_ckpt_to_keep == 2
    assert config.trainer.resume_mode == "disable"
    assert config.trainer.seed == config.engine.seed == 179
    assert "hf_model" in config.checkpoint.save_contents
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("field,value", [("max_length", 32), ("truncation", "right")])
def test_changed_tokenization_requires_new_cache(cached_preferences, tmp_path, field, value):
    cached_preferences[field] = value
    plan = SimpleNamespace(training=cached_preferences, target={})
    with pytest.raises(ValueError, match=f"training.{field} differs"):
        dpo_configuration(plan, tmp_path / "output")


def test_empty_native_dataloader_is_rejected(cached_preferences, tmp_path):
    cached_preferences["train_batch_size"] = 128
    plan = SimpleNamespace(training=cached_preferences, target={})
    with pytest.raises(ValueError, match="drops incomplete batches"):
        dpo_configuration(plan, tmp_path / "output")


def test_odd_microbatch_template_is_not_reinterpreted(cached_preferences, tmp_path):
    cached_preferences["micro_batch_size"] = 1
    plan = SimpleNamespace(training=cached_preferences, target={})
    with pytest.raises(ValueError, match="flattened chosen/rejected sequences"):
        dpo_configuration(plan, tmp_path / "output")


def test_incomplete_epochs_cannot_silently_prevent_final_export(cached_preferences, tmp_path):
    cached_preferences["total_epochs"] = 1
    plan = SimpleNamespace(training=cached_preferences, target={})
    with pytest.raises(ValueError, match="cannot supply training.total_steps"):
        dpo_configuration(plan, tmp_path / "output")


def test_template_cache_type_identity_is_not_coerced(cached_preferences, tmp_path):
    cached_preferences["apply_chat_template_kwargs"] = {"enable_thinking": 0}
    plan = SimpleNamespace(training=cached_preferences, target={})
    with pytest.raises(ValueError, match="template arguments differ"):
        dpo_configuration(plan, tmp_path / "output")


def test_capability_inventory_names_actual_training_and_artifact_owners():
    from alphahebe.workflows.baselines.unified import capability_matrix

    rows = capability_matrix()
    assert {(row["target"], row["backend"]) for row in rows if row["method"] == "dpo"} == {
        ("checkpoint", "verl-offline")
    }
    assert {row["backend"] for row in rows if row["method"] in {"sft", "grpo", "codapo"}} == {
        "verl"
    }
    opencode_source = next(
        row for row in rows if row["method"] == "meta_harness" and row["target"] == "opencode"
    )
    assert opencode_source["status"] == "experimental"
    assert "Text-only" in opencode_source["reason"]
