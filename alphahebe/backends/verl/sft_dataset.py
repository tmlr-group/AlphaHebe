"""verl's documented SFT dataset hook, preserving Diana's native token boundaries."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from alphahebe.model_opt_methods.sft.selection import SFTDataset

_VISION_SPECIAL_TOKENS = frozenset(
    {
        # Qwen2/2.5/3-VL family
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        # Common other multimodal families (Llama-3.2-Vision, LLaVA,
        # InternVL, Phi, Gemma). A denylist can never be exhaustive; treat
        # it as defense in depth and extend when a new checkpoint family
        # joins the supported set.
        "<|image|>",
        "<image>",
        "<img>",
        "<|image_1|>",
        "<start_of_image>",
        "<end_of_image>",
        "<video>",
    }
)


def _vision_token_ids(tokenizer, processor=None) -> frozenset[int]:
    """Token IDs the model reserves for image/video content, if any.

    Collects IDs from the tokenizer's added-token registry (existence is
    exact there) and from a processor's declared image/video token strings.
    """
    ids = set()
    added = getattr(tokenizer, "added_tokens_decoder", None) or {}
    ids.update(index for index, token in added.items() if str(token) in _VISION_SPECIAL_TOKENS)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    vocab = getattr(tokenizer, "get_vocab", lambda: {})() or {}
    candidates = set(_VISION_SPECIAL_TOKENS)
    for attribute in ("image_token", "video_token"):
        token = getattr(processor, attribute, None) if processor is not None else None
        if isinstance(token, str):
            candidates.add(token)
    for token in candidates:
        if token in vocab:
            index = convert(token) if convert else vocab[token]
            if isinstance(index, int) and index >= 0:
                ids.add(index)
    return frozenset(ids)


class NativeTokenDataset(Dataset):
    """One row per native model call, with context excluded from the SFT loss.

    A multimodal checkpoint is accepted as long as every authorized batch is
    text-only: the trainer may pass the model's processor, but supervised
    image/video tokens would need vision inputs this contract never builds,
    so any such token in a turn is rejected.
    """

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        if config.pad_mode != "no_padding" or config.truncation != "error":
            raise ValueError("native-token SFT requires no_padding and rejects truncation")
        if max_samples != -1:
            raise ValueError("select SFT samples in Hebe before constructing trainer data")
        paths = [parquet_files] if isinstance(parquet_files, str) else list(parquet_files)
        if len(paths) != 1:
            raise ValueError("SFT requires one complete, authorized training batch")
        vision_ids = _vision_token_ids(tokenizer, processor)
        batch = SFTDataset.from_dict(json.loads(Path(paths[0]).read_text()))
        self.rows = []
        for sample in batch.samples:
            for turn in sample.turns:
                ids = turn.prompt_token_ids + turn.response_token_ids
                if len(ids) > config.max_length:
                    raise ValueError("native token sequence exceeds trainer's maximum length")
                if max(ids) >= len(tokenizer):
                    raise ValueError("native token ID is outside the bound tokenizer vocabulary")
                if not vision_ids.isdisjoint(ids):
                    raise ValueError(
                        "native-token SFT supports text-only batches; found image/video tokens"
                    )
                self.rows.append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.long),
                        "position_ids": torch.arange(len(ids), dtype=torch.long),
                        "loss_mask": torch.tensor(
                            (0,) * len(turn.prompt_token_ids) + turn.response_mask,
                            dtype=torch.long,
                        ),
                    }
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return {key: value.clone() for key, value in self.rows[index].items()}
