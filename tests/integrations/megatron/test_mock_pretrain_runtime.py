"""Exercise the public Megatron entry and real providers with a CPU native double.

The 0.18 runtime signatures are the documented adapter contract. Native argument
parsing, model/corpus allocation and the outer engine are fixtures; Hebe's
selectors, registries, provider adapters and forward/loss implementation run.
"""

# ruff: noqa: E402 -- The real forward components require optional Torch.

from __future__ import annotations

import argparse
import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from alphahebe.integrations.megatron import main_pretrain
from alphahebe.integrations.megatron.base import (
    BaseDatasetProvider,
    BaseForwardStep,
    BaseModelBuilder,
)


def _native_runtime(monkeypatch, argv, *, fail_compute=False):
    observed = SimpleNamespace(losses=[], model_calls=[], dataset_calls=[], transfers=[])

    def module(name, **attributes):
        value = ModuleType(name)
        value.__path__ = []
        value.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, value)
        if "." in name:
            parent, attribute = name.rsplit(".", 1)
            if parent not in sys.modules:
                module(parent)
            monkeypatch.setattr(sys.modules[parent], attribute, value, raising=False)
        return value

    model_type, restart_store, groups = object(), object(), object()
    module("megatron.core.enums", ModelType=SimpleNamespace(encoder_or_decoder=model_type))

    def parse_and_validate_args(*, extra_args_provider, args_defaults):
        parser = argparse.ArgumentParser()
        parser.add_argument("--tokenizer-type")
        parser.add_argument("--tokenizer-model")
        parser.add_argument("--null-tokenizer-eod-id", type=int)
        parser.add_argument("--data-path", nargs="+", default=["operator-corpus"])
        parser.add_argument("--mock-data", action="store_true")
        parser.add_argument("--hidden-size", type=int, default=12)
        parser.add_argument("--seed", type=int, default=29)
        parser.add_argument("--seq-length", type=int, default=8)
        parser.add_argument("--train-iters", type=int, default=2)
        parser.add_argument("--global-batch-size", type=int, default=2)
        parser.set_defaults(
            num_layers=2,
            ffn_hidden_size=24,
            padded_vocab_size=32,
            transformer_impl="local",
            max_position_embeddings=16,
            fp16_lm_cross_entropy=False,
            untie_embeddings_and_output_weights=True,
            position_embedding_type="rope",
            rotary_percent=1.0,
            rotary_base=10000,
            use_rope_scaling=False,
            split="70,20,10",
            multiple_validation_sets=False,
            full_validation=False,
            data_cache_path=None,
            mmap_bin_files=True,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=True,
            create_attention_mask_in_dataloader=True,
            check_for_nan_in_loss_and_grad=True,
            **args_defaults,
        )
        observed.args = extra_args_provider(parser).parse_args(argv)
        return observed.args

    def convert_args(args):
        transformer = SimpleNamespace(
            hidden_size=args.hidden_size,
            num_moe_experts=None,
            moe_grouped_gemm=False,
            qk_layernorm=False,
            multi_latent_attention=False,
            experimental_attention_variant=None,
            normalization="RMSNorm",
            use_kitchen=False,
            use_kitchen_attention=False,
            kitchen_attention_backend=None,
        )
        observed.config = SimpleNamespace(args=args, transformer=transformer)
        return observed.config

    batch = {
        "tokens": torch.tensor([[1, 2, 3]]),
        "position_ids": torch.tensor([[0, 1, 2]]),
        "attention_mask": torch.ones(1, 3),
        "labels": torch.tensor([[0, 0, 0]]),
        "loss_mask": torch.tensor([[1.0, 0.0, 1.0]]),
    }

    class GPTModelDouble:
        def __init__(
            self,
            *,
            config,
            transformer_layer_spec,
            vocab_size,
            max_sequence_length,
            pre_process,
            post_process,
            fp16_lm_cross_entropy,
            parallel_output,
            share_embeddings_and_output_weights,
            position_embedding_type,
            rotary_percent,
            rotary_base,
            rope_scaling,
            mtp_block_spec,
            vp_stage,
            pg_collection,
        ):
            observed.model_kwargs = {
                "config": config,
                "vocab_size": vocab_size,
                "max_sequence_length": max_sequence_length,
                "pre_process": pre_process,
                "post_process": post_process,
                "vp_stage": vp_stage,
                "pg_collection": pg_collection,
                "share_embeddings_and_output_weights": share_embeddings_and_output_weights,
            }

        def __call__(self, tokens, position_ids, attention_mask, *, labels, loss_mask):
            observed.model_calls.append((tokens.clone(), labels.clone(), loss_mask.clone()))
            if fail_compute:
                raise RuntimeError("native forward failed")
            return (tokens.float() - labels.float()).square()

    def blended_builder(dataset_class, sample_counts, is_built_on_rank, config):
        observed.dataset_calls.append((dataset_class, list(sample_counts), config))
        assert is_built_on_rank()
        return SimpleNamespace(build=lambda: (SimpleNamespace(batch=batch), None, None))

    class GPTDataset:
        pass

    class MockGPTDataset:
        pass

    module("megatron.core.models.gpt", GPTModel=GPTModelDouble)
    module(
        "megatron.core.models.gpt.gpt_layer_specs",
        get_gpt_layer_local_spec=lambda *a, **k: ("local", a, k),
        get_gpt_layer_with_transformer_engine_spec=lambda *a, **k: ("te", a, k),
    )
    module(
        "megatron.core.datasets.gpt_dataset",
        GPTDataset=GPTDataset,
        MockGPTDataset=MockGPTDataset,
        GPTDatasetConfig=lambda **values: SimpleNamespace(**values),
    )
    module(
        "megatron.core.datasets.blended_megatron_dataset_builder",
        BlendedMegatronDatasetBuilder=blended_builder,
    )
    module(
        "megatron.core.tokenizers.utils.build_tokenizer",
        build_tokenizer=lambda args: SimpleNamespace(eod=args.null_tokenizer_eod_id),
    )

    def pretrain(config, dataset_provider, model_provider, kind, forward_step, *, store):
        observed.dispatched = (config, kind, store)
        assert dataset_provider.is_distributed
        counts = [config.args.global_batch_size * config.args.train_iters, 2, 1]
        train, _, _ = dataset_provider(counts, vp_stage=2)
        model = model_provider(
            pre_process=False,
            post_process=True,
            vp_stage=2,
            config=config.transformer,
            pg_collection=groups,
        )
        for _ in range(config.args.train_iters):
            output, loss = forward_step(iter([train.batch]), model)
            observed.losses.append(loss(output))

    module(
        "megatron.training",
        get_args=lambda: observed.args,
        print_rank_0=lambda message: None,
        pretrain=pretrain,
        set_startup_timestamps=lambda **values: setattr(observed, "timestamps", values),
        inprocess_restart=SimpleNamespace(
            maybe_wrap_for_inprocess_restart=lambda function: (function, restart_store)
        ),
    )
    module(
        "megatron.training.arguments",
        parse_and_validate_args=parse_and_validate_args,
        core_transformer_config_from_args=lambda args: observed.config.transformer,
    )
    module("megatron.training.argument_utils", pretrain_cfg_container_from_args=convert_args)
    module(
        "megatron.training.utils",
        get_blend_and_blend_per_split=lambda args: (tuple(args.data_path), None),
    )
    monkeypatch.setattr(
        torch.Tensor,
        "cuda",
        lambda tensor, non_blocking: observed.transfers.append(non_blocking) or tensor,
    )
    observed.model_type, observed.store, observed.groups = model_type, restart_store, groups
    observed.mock_dataset_type = MockGPTDataset
    observed.real_dataset_type = GPTDataset
    return observed


@pytest.mark.parametrize("mock_data", [False, True])
def test_mock_native_entry_runs_builtin_providers_and_masked_loss(monkeypatch, mock_data):
    argv = [
        "--tokenizer-type",
        "NullTokenizer",
        "--null-tokenizer-eod-id",
        "0",
        "--data-path",
        "caller-owned-corpus",
        "--hidden-size",
        "18",
        "--seq-length",
        "3",
        "--seed",
        "41",
        "--train-iters",
        "2",
    ]
    if mock_data:
        argv.append("--mock-data")
    observed = _native_runtime(monkeypatch, argv)

    main_pretrain.main_entry(extra_args_provider=main_pretrain._extra_args)

    assert observed.dispatched == (observed.config, observed.model_type, observed.store)
    chosen, counts, config = observed.dataset_calls[0]
    assert chosen is (observed.mock_dataset_type if mock_data else observed.real_dataset_type)
    assert counts == [4, 2, 1]
    assert config.random_seed == 41
    assert config.sequence_length == 3
    assert config.blend == ("caller-owned-corpus",)
    assert config.tokenizer.eod == 0
    assert observed.model_kwargs["vocab_size"] == 32
    assert observed.model_kwargs["config"] is observed.config.transformer
    assert observed.config.transformer.hidden_size == 18
    assert observed.model_kwargs["pg_collection"] is observed.groups
    assert observed.model_kwargs["vp_stage"] == 2
    assert observed.model_kwargs["pre_process"] is False
    assert observed.model_kwargs["share_embeddings_and_output_weights"] is False
    assert len(observed.losses) == len(observed.model_calls) == 2
    for loss, count, report in observed.losses:
        assert loss.item() == 10  # 1^2 + 3^2; the middle token's 2^2 is masked out.
        assert count.item() == 2
        assert report["lm loss"].tolist() == [10, 2]
    assert observed.transfers == [True] * 10
    assert observed.timestamps["program_start"] <= observed.timestamps["main_entry"]


def test_mock_native_failure_propagates_through_the_real_forward_adapter(monkeypatch):
    observed = _native_runtime(
        monkeypatch,
        ["--tokenizer-type", "NullTokenizer", "--null-tokenizer-eod-id", "9"],
        fail_compute=True,
    )
    with pytest.raises(RuntimeError, match="native forward failed"):
        main_pretrain.main_entry(extra_args_provider=main_pretrain._extra_args)
    assert len(observed.model_calls) == 1
    assert observed.losses == []


@pytest.mark.parametrize(
    ("argv", "error", "message"),
    [
        (["--arch", "not_registered"], ValueError, "Unknown architecture"),
        (["--tokenizer-type", "HuggingFaceTokenizer"], ValueError, "tokenizer-model"),
    ],
)
def test_mock_entry_refuses_invalid_components_before_native_training(
    monkeypatch, argv, error, message
):
    if "--arch" in argv:
        argv = [*argv, "--tokenizer-type", "NullTokenizer", "--null-tokenizer-eod-id", "0"]
    observed = _native_runtime(monkeypatch, argv)
    with pytest.raises(error, match=message):
        main_pretrain.main_entry(extra_args_provider=main_pretrain._extra_args)
    assert not hasattr(observed, "dispatched")
    assert not observed.model_calls


def test_mock_entry_resolves_caller_supplied_components_without_registering_aliases(monkeypatch):
    plugin = ModuleType("caller_training_components")
    calls = []

    class Dataset(BaseDatasetProvider):
        def build_datasets(self, counts, vp_stage=None):
            calls.append(("dataset", counts, vp_stage))
            return (
                SimpleNamespace(
                    batch={"tokens": torch.tensor([2.0]), "loss_mask": torch.tensor([1.0])}
                ),
                None,
                None,
            )

    class Model(BaseModelBuilder):
        def build(
            self, args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None
        ):
            calls.append(
                (
                    "model",
                    args.hidden_size,
                    pre_process,
                    post_process,
                    vp_stage,
                    config,
                    pg_collection,
                )
            )
            return lambda tokens: tokens * args.hidden_size

    class Forward(BaseForwardStep):
        def get_batch(self, iterator):
            return next(iterator)

        def compute(self, batch, model):
            return model(batch["tokens"])

        def loss_func(self, mask, output):
            return (output * mask).sum(), mask.sum(), {"custom": True}

    plugin.Dataset, plugin.Model, plugin.Forward = Dataset, Model, Forward
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    observed = _native_runtime(
        monkeypatch,
        [
            "--tokenizer-type",
            "NullTokenizer",
            "--null-tokenizer-eod-id",
            "0",
            "--dataset",
            "custom:caller_training_components:Dataset",
            "--arch",
            "custom:caller_training_components:Model",
            "--forward",
            "custom:caller_training_components:Forward",
            "--hidden-size",
            "7",
        ],
    )
    main_pretrain.main_entry(extra_args_provider=main_pretrain._extra_args)
    assert calls[0] == ("dataset", [4, 2, 1], 2)
    assert calls[1][1:5] == (7, False, True, 2)
    assert calls[1][5] is observed.config.transformer
    assert calls[1][6] is observed.groups
    assert [loss.item() for loss, _, _ in observed.losses] == [14, 14]
