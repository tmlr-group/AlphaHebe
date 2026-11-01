"""Convert a native checkpoint using caller-owned tensor mapping/config files.

This entry is separate from the registered implementation so ``python -m``
does not execute a registered converter a second time under ``__main__``.
"""

from __future__ import annotations

import argparse

from alphahebe.integrations.megatron.converters import get_converter


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an mcore checkpoint to HuggingFace via a mapping."
    )
    parser.add_argument("--mcore", required=True, help="Megatron torch_dist checkpoint directory")
    parser.add_argument("--out", required=True, help="output HuggingFace model directory")
    parser.add_argument("--mapping", required=True, help="mapping JSON path")
    parser.add_argument("--config", required=True, help="HuggingFace config.json path")
    parser.add_argument("--num-layers", type=int, default=None)
    args = parser.parse_args()
    get_converter("mapping").export(
        args.mcore,
        args.out,
        mapping=args.mapping,
        config=args.config,
        num_layers=args.num_layers,
    )


if __name__ == "__main__":
    main()
