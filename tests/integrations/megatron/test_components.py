"""Dependency-free component and native-call-shape contracts.

These constructed fixtures exercise migration boundaries, not Megatron kernels
or a numerical training run. Converter tests exercise actual CPU tensors.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from importlib.resources import files
from types import ModuleType, SimpleNamespace

import pytest

from alphahebe.integrations.megatron.adapters import (
    make_dataset_provider,
    make_forward_step,
    make_model_provider,
)
from alphahebe.integrations.megatron.base import (
    BaseDatasetProvider,
    BaseForwardStep,
    BaseModelBuilder,
    Registry,
)
from alphahebe.integrations.megatron.main_pretrain import _extra_args
from alphahebe.integrations.megatron.tokenizers import get_tokenizer


def test_component_contracts_import_without_optional_training_packages():
    script = """
import importlib.abc
import sys
class DenyOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'alphaapollo', 'torch', 'verl', 'megatron', 'ray', 'transformers'
        }:
            raise AssertionError('unexpected optional import: ' + fullname)
sys.meta_path.insert(0, DenyOptional())
from alphahebe.integrations.megatron import adapters, archs, base, main_pretrain, tokenizers
assert callable(main_pretrain.main_entry)
assert base.Registry('fixture').names() == []
assert tokenizers.get_tokenizer('null').name == 'null'
assert set(archs.ARCHS.names()) == {'gpt', 'bert', 'causal_mlp', 'example_custom', 'myarch'}
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_registry_owns_unique_factories_and_constructs_fresh_components():
    registry = Registry("fixture")

    class Component:
        pass

    registry.register("chosen")(Component)
    registry.register("chosen")(Component)
    assert registry.names() == ["chosen"]
    assert registry.get("chosen") is not registry.get("chosen")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        registry.register("chosen")(object)
    with pytest.raises(ValueError, match="Unknown fixture"):
        registry.get("missing")


def test_custom_component_uses_the_callers_importable_factory(tmp_path, monkeypatch):
    plugin = tmp_path / "megatron_contract_plugin.py"
    plugin.write_text("class Component:\n    name = 'caller-component'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = Registry("fixture")
    component = registry.get_or_custom("custom:megatron_contract_plugin:Component")
    assert component.name == "caller-component"
    with pytest.raises(ValueError, match="needs '<module>:<attr>'"):
        registry.get_or_custom("custom:Component")
    with pytest.raises(AttributeError, match="has no attribute 'Missing'"):
        registry.get_or_custom("custom:megatron_contract_plugin:Missing")


def test_dataset_and_model_adapters_preserve_native_call_arguments(monkeypatch):
    class DatasetProvider(BaseDatasetProvider):
        def build_datasets(self, train_val_test_num_samples, vp_stage=None):
            return tuple((count, vp_stage) for count in train_val_test_num_samples)

    dataset_provider = make_dataset_provider(DatasetProvider())
    assert dataset_provider.is_distributed is True
    assert dataset_provider([2, 3, 4], vp_stage=5) == ((2, 5), (3, 5), (4, 5))

    args = SimpleNamespace(model="caller-owned")
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    megatron = ModuleType("megatron")
    megatron.__path__ = []
    megatron.training = training
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.training", training)

    class ModelBuilder(BaseModelBuilder):
        def build(
            self, args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None
        ):
            return args, pre_process, post_process, vp_stage, config, pg_collection

    model_provider = make_model_provider(ModelBuilder())
    config, groups = object(), object()
    assert model_provider(False, True, 3, config, groups) == (
        args,
        False,
        True,
        3,
        config,
        groups,
    )


def test_forward_template_binds_the_same_batch_mask_to_native_loss():
    class Forward(BaseForwardStep):
        def get_batch(self, data_iterator):
            return next(data_iterator)

        def compute(self, batch, model):
            return model(batch["tokens"])

        def loss_func(self, loss_mask, output_tensor):
            return loss_mask, output_tensor, {"observed": True}

    forward = make_forward_step(Forward())
    output, loss = forward(iter([{"tokens": "tokens", "loss_mask": "mask"}]), str.upper)
    assert output == "TOKENS"
    assert loss(output) == ("mask", "TOKENS", {"observed": True})


@pytest.mark.parametrize("unsupported", [["--converter", "qwen2"], ["--load-hf", "checkpoint"]])
def test_native_selectors_reject_unsupported_flags(unsupported):
    parser = _extra_args(argparse.ArgumentParser())
    args = parser.parse_args(["--arch", "custom:plugin:Architecture", "--dataset", "mock"])
    assert args.arch == "custom:plugin:Architecture"
    assert args.dataset == "mock"
    assert args.forward == "causal_lm"
    with pytest.raises(SystemExit) as error:
        parser.parse_args(unsupported)
    assert error.value.code == 2


def test_unsupported_hf_warm_start_fails_before_native_model_imports():
    from alphahebe.integrations.megatron.archs import get_model_builder

    builder = get_model_builder("gpt")
    with pytest.raises(NotImplementedError, match="HF-to-Megatron"):
        builder.build(SimpleNamespace(load_hf="caller-model"), True, True)


def test_tokenizer_components_validate_the_native_tokenizer_inputs():
    args = SimpleNamespace()
    with pytest.raises(ValueError, match="requires --tokenizer-model"):
        get_tokenizer("huggingface").apply(args)
    args.tokenizer_model = "caller-tokenizer"
    get_tokenizer("HuggingFaceTokenizer").apply(args)
    assert args.tokenizer_type == "HuggingFaceTokenizer"
    with pytest.raises(ValueError, match="requires --null-tokenizer-eod-id"):
        get_tokenizer("null").apply(args)
    args.null_tokenizer_eod_id = 23
    get_tokenizer("NullTokenizer").apply(args)
    assert args.tokenizer_type == "NullTokenizer"
    assert args.null_tokenizer_eod_id == 23


def test_conversion_templates_and_hf_model_are_packaged_resources():
    resources = files("alphahebe.integrations.megatron")
    mapping = json.loads(resources.joinpath("converters/examples/qwen2_mapping.json").read_text())
    config = json.loads(resources.joinpath("converters/examples/qwen2_config.json").read_text())
    assert mapping["rules"] and config["model_type"] == "qwen2"
    model = resources.joinpath("converters/hf_models/modeling_causal_mlp.py")
    compile(model.read_text(), str(model), "exec")


def test_zero_is_a_valid_explicit_diffusion_mask_token():
    pytest.importorskip("torch")
    from alphahebe.integrations.megatron.forward.masked_diffusion import MaskedDiffusionForward

    args = SimpleNamespace(diff_mask_id=0, diff_t_min=0.1, diff_t_max=0.9)
    assert MaskedDiffusionForward()._diffusion_args(args) == (0, 0.1, 0.9)
    args.diff_mask_id = None
    with pytest.raises(ValueError, match="requires --diff-mask-id"):
        MaskedDiffusionForward()._diffusion_args(args)
