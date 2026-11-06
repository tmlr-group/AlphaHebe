"""Local full-weight safetensors loading with verified model/tokenizer identity.

No downloads, remote model code, pickle weights, or implicit adapter merging.
Imports remain lazy so ordinary optimization does not require torch/transformers.
"""

from __future__ import annotations

import json
from pathlib import Path

from alphahebe.artifacts.model import ModelCheckpoint

_TOKENIZER_FILES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
}


def capture_checkpoint(directory: str | Path) -> ModelCheckpoint:
    root = Path(directory)
    tokenizer_files = tuple(sorted(name for name in _TOKENIZER_FILES if (root / name).is_file()))
    # Transformers versions persist templates either in this file or in tokenizer_config.
    template_files = (
        ("chat_template.jinja",)
        if (root / "chat_template.jinja").is_file()
        else ("tokenizer_config.json",)
    )
    checkpoint = ModelCheckpoint.capture(
        root,
        format="huggingface-safetensors-full",
        tokenizer_files=tokenizer_files,
        template_files=template_files,
    )
    resolve_checkpoint(checkpoint)
    return checkpoint


def validate_checkpoint(checkpoint: ModelCheckpoint) -> Path:
    return _validate_layout(checkpoint, checkpoint.verify())


def resolve_checkpoint(checkpoint: ModelCheckpoint) -> Path:
    """Resolve a trusted published version without a full-weight hash pass."""
    return _validate_layout(checkpoint, checkpoint.resolve_directory())


def _validate_layout(checkpoint: ModelCheckpoint, root: Path) -> Path:
    if checkpoint.format != "huggingface-safetensors-full":
        raise ValueError("only full Hugging Face safetensors checkpoints are supported")
    names = {item.path for item in checkpoint.files}
    if "config.json" not in names or "tokenizer_config.json" not in names:
        raise ValueError("checkpoint requires model and tokenizer configuration")
    if any(name.endswith((".py", ".bin", ".pt", ".pth")) for name in names):
        raise ValueError("remote model code and pickle weights are unsupported")
    if "adapter_config.json" in names:
        raise ValueError("adapter-only or implicitly merged checkpoints are unsupported")
    expected_tokenizer = tuple(sorted(names & _TOKENIZER_FILES))
    expected_template = (
        ("chat_template.jinja",) if "chat_template.jinja" in names else ("tokenizer_config.json",)
    )
    if (
        checkpoint.tokenizer_files != expected_tokenizer
        or checkpoint.template_files != expected_template
    ):
        raise ValueError("checkpoint component classification differs from loader contract")
    if "model.safetensors" not in names:
        if "model.safetensors.index.json" not in names:
            raise ValueError("checkpoint has no full safetensors weights")
        index = json.loads((root / "model.safetensors.index.json").read_text())
        shards = set(index["weight_map"].values())
        if (
            not shards
            or not shards <= names
            or any(not name.endswith(".safetensors") for name in shards)
        ):
            raise ValueError("checkpoint weight index references missing/unsupported shards")
    tokenizer_config = json.loads((root / "tokenizer_config.json").read_text())
    if "chat_template.jinja" not in names and not tokenizer_config.get("chat_template"):
        raise ValueError("checkpoint must contain an explicit chat template")
    return root


def load_checkpoint(checkpoint: ModelCheckpoint, *, device: str = "cpu"):
    """Load a published bundle while its publisher retains the directory lease."""
    root = resolve_checkpoint(checkpoint)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    resolve_checkpoint(checkpoint)
    return model, tokenizer
