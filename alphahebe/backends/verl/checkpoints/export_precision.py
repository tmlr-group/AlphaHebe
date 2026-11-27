"""Preserve native full-weight precision in the published HF configuration."""

import json
from pathlib import Path


def preserve_export_precision(directory: Path) -> None:
    """Set auto-load dtype from saved tensors, before capturing the new artifact.

    The caller owns this disposable export; never apply this to the baseline or
    raw trainer evidence. verl's HF exporter constructs a BF16 empty model even
    when it saves FP32 actor tensors, so its config can silently round updates on
    reload. Read headers only and reject mixed/quantized exports: this adapter
    supports one full-weight floating dtype, not an implicit conversion policy.
    """
    from safetensors import safe_open

    dtypes = set()
    for shard in directory.rglob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            dtypes.update(handle.get_slice(key).get_dtype() for key in handle.keys())
    supported = {"F32": "float32", "BF16": "bfloat16", "F16": "float16"}
    if len(dtypes) != 1 or next(iter(dtypes)) not in supported:
        raise ValueError(f"full-weight export requires one supported floating dtype: {dtypes}")
    dtype = supported[next(iter(dtypes))]
    path = directory / "config.json"
    config = json.loads(path.read_text())
    config["dtype"] = dtype
    # Older Transformers consumers use this spelling. Never leave conflicting
    # metadata when the trainer has written it.
    if "torch_dtype" in config:
        config["torch_dtype"] = dtype
    path.write_text(json.dumps(config, indent=2) + "\n")
