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

"""Static chosen/rejected data for offline preference optimization."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphahebe.integrations.bindings.huggingface import capture_checkpoint

REF_CHOSEN_COLUMN = "ref_logprob_chosen"
REF_REJECTED_COLUMN = "ref_logprob_rejected"
REFERENCE_METADATA_SCHEMA_VERSION = 3


def reference_model_identity(model: str, revision: str | None) -> dict[str, Any]:
    """Bind local load inputs or name an immutable remote revision explicitly.

    Local references use Hebe's full safetensors checkpoint contract. Remote
    identity records the requested Git commit; it is not a local content
    attestation. Branches and tags cannot safely identify a reusable logp cache.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("reference_model_path must be a nonempty model path or ID")
    path = Path(model).expanduser()
    if path.exists() or path.is_symlink():
        checkpoint = capture_checkpoint(path)
        return {
            "kind": "local_checkpoint",
            "format": checkpoint.format,
            "policy": asdict(checkpoint.policy),
        }
    if path.is_absolute() or model.startswith((".", "~")):
        raise ValueError("local reference checkpoint directory does not exist")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("remote reference model requires an immutable 40-hex commit revision")
    return {"kind": "remote_revision", "model": model, "revision": revision.lower()}


def _to_python(value: Any) -> Any:
    """Convert parquet/Arrow nested values into ordinary Python containers."""

    if isinstance(value, np.ndarray):
        return [_to_python(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _to_python(value.item())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_to_python(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _to_python(item) for key, item in value.items()}
    if hasattr(value, "as_py"):
        return _to_python(value.as_py())
    if value is pd.NA or isinstance(value, float) and math.isnan(value):
        return None
    return value


def tokenizer_fingerprint(tokenizer: Any) -> str:
    """Hash tokenization semantics while ignoring where the tokenizer was loaded from."""

    payload = {
        "chat_template": str(getattr(tokenizer, "chat_template", "")),
        "vocab_size": int(getattr(tokenizer, "vocab_size", -1)),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
    }
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    if backend_tokenizer is not None and hasattr(backend_tokenizer, "to_str"):
        payload["backend_tokenizer"] = backend_tokenizer.to_str()
    elif callable(getattr(tokenizer, "get_vocab", None)):
        payload["vocab"] = sorted(
            (str(token), int(token_id)) for token, token_id in tokenizer.get_vocab().items()
        )
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reference_metadata_path(parquet_path: str | Path) -> Path:
    return Path(f"{parquet_path}.refmeta.json")


def preference_dataset_fingerprint(
    dataframe: pd.DataFrame,
    *,
    prompt_key: str,
    chosen_key: str,
    rejected_key: str,
) -> str:
    """Hash preference inputs and cached reference log-probabilities in row order."""

    columns = (
        prompt_key,
        chosen_key,
        rejected_key,
        REF_CHOSEN_COLUMN,
        REF_REJECTED_COLUMN,
    )
    missing = sorted(set(columns).difference(dataframe.columns))
    if missing:
        raise ValueError(f"Preference dataframe is missing fingerprint columns: {missing}")

    digest = hashlib.sha256()
    header = json.dumps(
        {"format_version": 1, "columns": columns, "num_preferences": len(dataframe)},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest.update(len(header).to_bytes(8, "big"))
    digest.update(header)
    for values in dataframe.loc[:, list(columns)].itertuples(index=False, name=None):
        encoded = json.dumps(
            [_to_python(value) for value in values],
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def build_reference_metadata(
    dataframe: pd.DataFrame,
    *,
    tokenizer: Any,
    reference_model_path: str,
    reference_model_revision: str | None,
    max_length: int,
    truncation: str,
    prompt_key: str,
    chosen_key: str,
    rejected_key: str,
    apply_chat_template_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the cache contract shared by preprocessing and training."""

    return {
        "schema_version": REFERENCE_METADATA_SCHEMA_VERSION,
        "reference_model_path": str(reference_model_path),
        "reference_model_revision": (
            None if reference_model_revision is None else str(reference_model_revision)
        ),
        "reference_model_identity": reference_model_identity(
            reference_model_path, reference_model_revision
        ),
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "max_length": int(max_length),
        "truncation": str(truncation),
        "prompt_key": str(prompt_key),
        "chosen_key": str(chosen_key),
        "rejected_key": str(rejected_key),
        "apply_chat_template_kwargs": _to_python(apply_chat_template_kwargs),
        "dataset_fingerprint": preference_dataset_fingerprint(
            dataframe,
            prompt_key=prompt_key,
            chosen_key=chosen_key,
            rejected_key=rejected_key,
        ),
        "logp_normalization": "sum",
        "num_preferences": len(dataframe),
    }
