"""Builder for the native causal convolution/GLU language model.

The model graph lives in causal_mlp_model; importing this registry entry does
not require Megatron. Export uses get_converter('causal_mlp') and the packaged
HF modeling implementation under converters/hf_models.
"""

from __future__ import annotations

from alphahebe.integrations.megatron.archs import ARCHS
from alphahebe.integrations.megatron.base import BaseModelBuilder


@ARCHS.register("causal_mlp")
class CausalMLPArch(BaseModelBuilder):
    """Pluggable builder for the fully-custom causal MLP-Mixer LM."""

    name = "causal_mlp"

    def build(
        self, args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None
    ):
        from megatron.training import print_rank_0
        from megatron.training.arguments import core_transformer_config_from_args

        from alphahebe.integrations.megatron.archs.causal_mlp_model import CausalMLPModel

        print_rank_0("[causal_mlp] building FULLY-CUSTOM causal MLP-Mixer LM (no attention) ...")
        if config is None:
            config = core_transformer_config_from_args(args)
        return CausalMLPModel(
            config=config,
            vocab_size=args.padded_vocab_size,
            num_layers=args.num_layers,
            hidden_size=args.hidden_size,
            ffn_size=args.ffn_hidden_size,
            conv_kernel=8,
        )
