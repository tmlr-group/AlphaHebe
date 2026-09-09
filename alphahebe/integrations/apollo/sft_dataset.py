"""verl's documented SFT dataset hook, preserving Diana's native token boundaries."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from alphahebe.search.model.sampling import TrainingBatch


class NativeTokenDataset(Dataset):
    """One row per native model call, with context excluded from the SFT loss."""

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        if processor is not None:
            raise ValueError("native-token SFT currently supports text-only models")
        if config.pad_mode != "no_padding" or config.truncation != "error":
            raise ValueError("native-token SFT requires no_padding and rejects truncation")
        if max_samples != -1:
            raise ValueError("select SFT samples in Hebe before constructing trainer data")
        paths = [parquet_files] if isinstance(parquet_files, str) else list(parquet_files)
        if len(paths) != 1:
            raise ValueError("SFT requires one complete, authorized training batch")
        batch = TrainingBatch.from_dict(json.loads(Path(paths[0]).read_text()))
        batch.validate_for("sft")
        self.rows = []
        for sample in batch.samples:
            for turn in sample.turns:
                ids = turn.prompt_token_ids + turn.response_token_ids
                if len(ids) > config.max_length:
                    raise ValueError("native token sequence exceeds trainer's maximum length")
                if max(ids) >= len(tokenizer):
                    raise ValueError("native token ID is outside the bound tokenizer vocabulary")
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
