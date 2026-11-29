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

"""Native rollout publication identity, separate from checkpoint content identity."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class RolloutPublication:
    """The synchronized engine version that produced a token-native batch.

    Checkpoint file digests remain ``ModelCheckpoint.policy``. These fields
    identify the live publication and tokenizer/template stamp, not saved weights.
    """

    policy_model: str
    tokenizer_id: str
    weights_version: str = ""
    tokenizer_fingerprint: str = ""
    chat_template_fingerprint: str = ""
    actor: str = ""

    def __post_init__(self) -> None:
        for name in ("policy_model", "tokenizer_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"RolloutPublication.{name} must be a non-empty string")
        for name in (
            "weights_version",
            "tokenizer_fingerprint",
            "chat_template_fingerprint",
            "actor",
        ):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"RolloutPublication.{name} must be a string")


def tokenizer_fingerprints(tokenizer: Any, tokenizer_id: str) -> tuple[str, str]:
    """Preserve the tokenizer/template stamps used by the previous training path."""
    init_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
    revision = str(
        getattr(tokenizer, "_commit_hash", "")
        or init_kwargs.get("_commit_hash", "")
        or init_kwargs.get("revision", "")
    )
    added_tokens = getattr(tokenizer, "added_tokens_encoder", {}) or {}
    tokenizer_identity = json.dumps(
        {
            "id": tokenizer_id,
            "revision": revision,
            "vocab_size": getattr(tokenizer, "vocab_size", None),
            "added_tokens": sorted(
                (str(token), int(index)) for token, index in added_tokens.items()
            ),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    chat_template = getattr(tokenizer, "chat_template", None)
    if not isinstance(chat_template, str) or not chat_template.strip():
        get_chat_template = getattr(tokenizer, "get_chat_template", None)
        chat_template = get_chat_template() if callable(get_chat_template) else None
    if not isinstance(chat_template, str) or not chat_template.strip():
        raise ValueError("training tokenizer must expose the chat template used for rollout")
    return tuple(
        hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
        for value in (tokenizer_identity, chat_template)
    )


def synchronize_rollout_weights(
    *,
    checkpoint_manager: Any,
    publication: RolloutPublication,
    global_step: int,
    previous_sync_count: int,
) -> tuple[RolloutPublication, int]:
    """Synchronize replicas before returning their new immutable publication."""
    if not isinstance(publication, RolloutPublication):
        raise TypeError("publication must be a RolloutPublication")
    for name, value in (("global_step", global_step), ("previous_sync_count", previous_sync_count)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    checkpoint_manager.update_weights(global_step)
    sync_count = previous_sync_count + 1
    return replace(publication, weights_version=f"step-{global_step}-sync-{sync_count}"), sync_count
