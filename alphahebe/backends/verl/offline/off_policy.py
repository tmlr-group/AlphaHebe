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

"""Native SFT and offline paired-preference training over the pinned verl engine.

Inspect a packaged recipe without allocating a model:
    python -m alphahebe.backends.verl.offline.off_policy --config-name dpo --cfg job

Training uses the native distributed entry point, for example:
    torchrun --standalone --nproc-per-node=2 \\
        -m alphahebe.backends.verl.offline.off_policy --config-name dpo \\
        model.path=/absolute/model data.train_files=/absolute/preferences.parquet

The DPO reference cache must be prepared separately with the same tokenizer,
template options and explicit reference model identity. This entry does not
sample trajectories or replace Diana's sampler/evaluator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

OFF_POLICY_TRAINING_API_VERSION = 1


def normalize_training_namespace(config):
    """Translate the two legacy training keys without modifying the caller's config."""
    legacy = config.get("alphaapollo", {})
    if not isinstance(legacy, Mapping):
        return config
    keys = tuple(key for key in ("off_policy_algo", "dpo") if key in legacy)
    if not keys:
        return config
    from omegaconf import OmegaConf, open_dict, read_write

    canonical = config.get("alphahebe", {})
    if not isinstance(canonical, Mapping):
        raise ValueError("alphahebe training configuration must be a mapping")
    for key in keys:
        if key in canonical and canonical[key] != legacy[key]:
            raise ValueError(f"conflicting alphaapollo.{key} and alphahebe.{key}")
    normalized = deepcopy(config)
    if OmegaConf.is_config(normalized):
        # Keep legacy nodes at their original location: moving a raw node changes
        # relative interpolation scope. A canonical alias shares that one owner.
        # Existing canonical values remain authoritative when both were supplied.
        with read_write(normalized), open_dict(normalized):
            if "alphahebe" not in normalized:
                normalized["alphahebe"] = {}
            target = normalized["alphahebe"]
            old = normalized["alphaapollo"]
            raw_target = OmegaConf.to_container(target, resolve=False)
            with read_write(target), open_dict(target), read_write(old), open_dict(old):
                for key in keys:
                    legacy_alias = "${alphaapollo." + key + "}"
                    if key not in target:
                        target[key] = legacy_alias
                    elif raw_target[key] != legacy_alias:
                        old[key] = "${alphahebe." + key + "}"
    else:
        target = normalized.setdefault("alphahebe", {})
        for key in keys:
            if key not in target:
                target[key] = normalized["alphaapollo"][key]
            normalized["alphaapollo"][key] = target[key]
    return normalized


def main_entry(config):
    """Dispatch native optimizer updates; optional trainer imports stay at use."""
    config = normalize_training_namespace(config)
    algorithm = str(config.get("alphahebe", {}).get("off_policy_algo", "sft"))
    if algorithm not in {"sft", "dpo"}:
        raise ValueError(f"Unsupported off-policy algorithm: {algorithm!r}")
    model = config.get("model", {})
    data = config.get("data", {})
    model_path = model.get("path") if isinstance(model, Mapping) else None
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("model.path requires an explicit model path or ID")
    train_files = data.get("train_files") if isinstance(data, Mapping) else None
    if isinstance(train_files, str):
        valid_files = bool(train_files.strip())
    else:
        valid_files = (
            isinstance(train_files, Sequence)
            and not isinstance(train_files, (bytes, bytearray))
            and len(train_files) > 0
            and all(isinstance(path, str) and path.strip() for path in train_files)
        )
    if not valid_files:
        raise ValueError("data.train_files requires explicit training data path(s)")

    from alphahebe.backends.verl.runtime.provenance import verify_runtime

    verify_runtime()

    from verl.trainer.sft_trainer import auto_set_device

    auto_set_device(config)
    if algorithm == "sft":
        from verl.trainer.sft_trainer import run_sft

        run_sft(config)
    else:
        from alphahebe.backends.verl.offline.dpo import run_dpo

        run_dpo(config)


def main():
    """Expose the backend command through the Core application."""
    from alphacore_cli.off_policy import main as cli_main

    return cli_main()


if __name__ == "__main__":
    main()
