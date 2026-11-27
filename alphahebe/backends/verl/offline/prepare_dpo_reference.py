# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Precompute frozen-reference completion log-probabilities for offline DPO.

This is deliberately a separate process from policy training: after it exits,
the DPO FSDP job holds only the trainable policy model.

Version 3 cache metadata binds local references to Hebe's verified full
safetensors bundle. Remote IDs require an immutable commit and are recorded as
remote revision identities rather than local content attestations.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F


def _pad_sequences(
    sequences: list[dict[str, torch.Tensor]],
    *,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_length = max(sequence["input_ids"].shape[0] for sequence in sequences)
    batch_size = len(sequences)
    input_ids = torch.full((batch_size, max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_length), dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        length = sequence["input_ids"].shape[0]
        input_ids[index, :length] = sequence["input_ids"]
        attention_mask[index, :length] = 1
        loss_mask[index, :length] = sequence["loss_mask"].to(torch.bool)
    return input_ids, attention_mask, loss_mask


def completion_logps_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Independent padded-forward oracle used to create the reference cache."""

    if logits.shape[:2] != input_ids.shape or input_ids.shape != loss_mask.shape:
        raise ValueError("logits, input_ids, and loss_mask have incompatible shapes")
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = loss_mask[:, 1:].to(logits.dtype)
    valid_tokens = shift_mask.sum(dim=-1)
    if torch.any(valid_tokens <= 0):
        raise ValueError("Every DPO sequence must contain at least one completion token")
    token_logps = -F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape_as(shift_labels)
    return (token_logps * shift_mask).sum(dim=-1)


def prepare_reference_cache(
    input_path,
    output_path,
    *,
    model_path,
    revision=None,
    batch_size=4,
    max_length=2048,
    truncation="error",
    prompt_key="prompt",
    chosen_key="chosen",
    rejected_key="rejected",
    apply_chat_template_kwargs=None,
    trust_remote_code=False,
    device=None,
) -> None:
    """Compute and publish a cache bound to the exact loaded preferences and reference."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from alphahebe.backends.verl.offline.preference_dataset import (
        REF_CHOSEN_COLUMN,
        REF_REJECTED_COLUMN,
        PairedPreferenceDataset,
        build_reference_metadata,
        reference_metadata_path,
        reference_model_identity,
    )

    apply_chat_template_kwargs = (
        {} if apply_chat_template_kwargs is None else apply_chat_template_kwargs
    )

    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    initial_reference_identity = reference_model_identity(model_path, revision)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("Reference tokenizer must define either pad_token_id or eos_token_id")

    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
        torch_dtype=model_dtype,
    ).to(device)
    model.eval()

    data_config = {
        "pad_mode": "no_padding",
        "max_length": max_length,
        "truncation": truncation,
        "prompt_key": prompt_key,
        "chosen_key": chosen_key,
        "rejected_key": rejected_key,
        "apply_chat_template_kwargs": apply_chat_template_kwargs,
        "require_reference_logps": False,
        "validate_reference_metadata": False,
    }
    dataset = PairedPreferenceDataset(
        parquet_files=str(input_path) if isinstance(input_path, Path) else input_path,
        tokenizer=tokenizer,
        config=data_config,
        processor=None,
    )
    # Publish the snapshot that supplies tokenized rows. Re-reading a mutable
    # source file after the forwards could join old logps onto different text.
    # Materialize Arrow-backed values so nested dtype metadata does not prevent
    # ordinary Pandas readers from reopening the emitted parquet.
    dataframe = dataset.dataframe.astype(object).copy()

    chosen_logps: list[float] = []
    rejected_logps: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            items = [
                dataset[index] for index in range(start, min(start + batch_size, len(dataset)))
            ]
            sequences = [
                sequence for item in items for sequence in (item["chosen"], item["rejected"])
            ]
            input_ids, attention_mask, loss_mask = _pad_sequences(
                sequences, pad_token_id=pad_token_id
            )
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            loss_mask = loss_mask.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            sequence_logps = (
                completion_logps_from_logits(outputs.logits, input_ids, loss_mask).float().cpu()
            )
            chosen_logps.extend(sequence_logps[0::2].tolist())
            rejected_logps.extend(sequence_logps[1::2].tolist())

    if len(dataframe) != len(chosen_logps):
        raise RuntimeError(
            f"Reference output size mismatch: {len(chosen_logps)} != {len(dataframe)}"
        )
    dataframe[REF_CHOSEN_COLUMN] = chosen_logps
    dataframe[REF_REJECTED_COLUMN] = rejected_logps

    output_path = Path(output_path).expanduser()
    metadata = build_reference_metadata(
        dataframe,
        tokenizer=tokenizer,
        reference_model_path=model_path,
        reference_model_revision=revision,
        max_length=max_length,
        truncation=truncation,
        prompt_key=prompt_key,
        chosen_key=chosen_key,
        rejected_key=rejected_key,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
    )
    if metadata["reference_model_identity"] != initial_reference_identity:
        raise ValueError("reference checkpoint changed while computing its log-probability cache")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_parquet(output_path, index=False)
    reference_metadata_path(output_path).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main():
    """Forward the legacy command to the Core application."""
    from alphacore_cli.improvement.dpo_reference import main

    return main()


if __name__ == "__main__":
    main()
