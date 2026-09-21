"""verl's documented SFT dataset hook, preserving Diana's native token boundaries."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from alphahebe.search.model.selection import SFTDataset

_VISION_SPECIAL_TOKENS = frozenset(
    {
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    }
)


def _vision_token_ids(tokenizer) -> frozenset[int]:
    """Token IDs the model reserves for image/video content, if any."""
    added = getattr(tokenizer, "added_tokens_decoder", None) or {}
    return frozenset(
        index for index, token in added.items() if str(token) in _VISION_SPECIAL_TOKENS
    )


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
        vision_ids = _vision_token_ids(tokenizer)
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
