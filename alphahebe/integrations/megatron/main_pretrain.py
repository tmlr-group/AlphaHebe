"""AlphaHebe pretrain entry point (Megatron-LM, verl-free) — modular component version.

Drives Megatron-LM's config-container pretrain path against mcore 0.18 (the version
``megatron-bridge`` 0.5.0 pins), assembling the pipeline from pluggable, registry-backed
components:

    --dataset   <name|custom:mod:Cls>   datasets/     -> BaseDatasetProvider
    --arch      <name|custom:mod:Cls>   archs/        -> BaseModelBuilder
    --forward   <name|custom:mod:Cls>   forward/      -> BaseForwardStep

The component instances are wrapped by ``adapters.py`` into Megatron's fixed provider
signatures, then passed to the 0.18 ``pretrain(cfg, datasets_provider, model_provider,
ModelType, forward_step)``. Megatron uses its OWN argparse (NOT Hydra) — launch with torchrun.

Tokenizer note: there is intentionally **no** ``--tokenizer`` selector. Megatron builds the
tokenizer *during* ``parse_and_validate_args`` (``megatron.training.global_vars._build_tokenizer``),
so the tokenizer type is fixed at parse time by Megatron's own ``--tokenizer-type`` flag and
cannot be changed afterward. The ``BaseTokenizer`` component (``tokenizers/``) is therefore
selected BY ``args.tokenizer_type`` and used only to *validate* its required args
(``--tokenizer-model`` for HF, ``--null-tokenizer-eod-id`` for NullTokenizer).

Backward-compat: if ``--dataset`` is omitted, it is inferred from the legacy Megatron args
(``--mock-data`` -> mock, else ``--data-path`` -> gpt_mmap), so existing scripts keep working.

The native engine contract targets Megatron-LM training APIs paired with
megatron-core 0.18. Heavy imports are inside ``main_entry`` so the module is
import-safe without a GPU. The caller owns runtime installation and launch.
"""

from __future__ import annotations

import time

# Capture program start time BEFORE any heavy import (Megatron's timing report).
_PROGRAM_START_TIME = time.time()


PRETRAINING_API_VERSION = 1


def _extra_args(parser):
    """Forward legacy selector imports to their Core application owner."""
    from alphacore_cli.pretraining import extra_args

    return extra_args(parser)


def main_entry(*, extra_args_provider, program_start_time=None) -> None:
    # Heavy / Megatron imports are deferred so `import ...main_pretrain` works without a GPU.
    from megatron.core.enums import ModelType
    from megatron.training import inprocess_restart, pretrain, set_startup_timestamps
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_and_validate_args

    from alphahebe.integrations.megatron.adapters import (
        make_dataset_provider,
        make_forward_step,
        make_model_provider,
    )
    from alphahebe.integrations.megatron.archs import get_model_builder
    from alphahebe.integrations.megatron.datasets import get_dataset_provider
    from alphahebe.integrations.megatron.forward import get_forward_step
    from alphahebe.integrations.megatron.tokenizers import TOKENIZERS, get_tokenizer

    _main_entry_time = time.time()
    set_startup_timestamps(
        program_start=_PROGRAM_START_TIME if program_start_time is None else program_start_time,
        main_entry=_main_entry_time,
    )

    # Megatron parses its own argparse namespace AND builds the tokenizer during this call
    # (global_vars._build_tokenizer), so --tokenizer-type must already be correct on the CLI.
    args = parse_and_validate_args(
        extra_args_provider=extra_args_provider,
        args_defaults={"tokenizer_type": "HuggingFaceTokenizer"},
    )

    # Validate the chosen tokenizer's required args via its BaseTokenizer component, selected BY
    # Megatron's --tokenizer-type. Tokenizer types not registered here are left to Megatron.
    if getattr(args, "tokenizer_type", None) in TOKENIZERS:
        get_tokenizer(args.tokenizer_type).apply(args)

    full_config = pretrain_cfg_container_from_args(args)

    # --- resolve the pluggable components from their registries (with legacy-arg fallbacks) ---
    dataset_name = args.dataset
    if dataset_name is None:  # --mock-data shortcut stays supported
        dataset_name = "mock" if getattr(args, "mock_data", False) else "gpt_mmap"
    dataset_provider = get_dataset_provider(dataset_name)
    model_builder = get_model_builder(getattr(args, "arch", "gpt"))
    forward = get_forward_step(args.forward)

    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    # Bind the components into Megatron's fixed-signature providers.
    datasets_provider = make_dataset_provider(dataset_provider)
    model_provider = make_model_provider(model_builder)
    forward_step = make_forward_step(forward)

    pretrain(
        full_config,
        datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        store=store,
    )


if __name__ == "__main__":
    from alphacore_cli.pretraining import main

    main()
