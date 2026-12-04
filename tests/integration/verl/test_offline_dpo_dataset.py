from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("torch", reason="optional native-training CPU contracts")
import torch

pytest.importorskip("verl", reason="pinned verl is required for dataset/microbatch contracts")

from alphahebe.backends.verl.offline.preference_dataset import (
    REF_CHOSEN_COLUMN,
    REF_REJECTED_COLUMN,
    PairedPreferenceCollator,
    PairedPreferenceDataset,
    build_reference_metadata,
    reference_metadata_path,
    reference_model_identity,
    tokenizer_fingerprint,
)
from alphahebe.backends.verl.offline.prepare_dpo_reference import completion_logps_from_logits


class FakeChatTokenizer:
    name_or_path = "fake-chat-tokenizer"
    chat_template = "fake-template"
    vocab_size = 64
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    @staticmethod
    def _text_ids(text):
        return [10 + (ord(char) % 40) for char in str(text)]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize
        prompt = [self.bos_token_id]
        assistant = None
        for message in messages:
            if message["role"] == "assistant":
                assistant = message["content"]
                break
            prompt.extend(self._text_ids(message["role"]))
            prompt.extend(self._text_ids(message["content"]))
        prompt.append(8)  # assistant generation prefix
        if add_generation_prompt:
            return prompt
        return [*prompt, *self._text_ids(assistant), self.eos_token_id]


def _write_preferences(path):
    pd.DataFrame(
        {
            "sample_id": ["p0", "p1"],
            "prompt": [
                [{"role": "user", "content": "q0"}],
                [{"role": "user", "content": "q1"}],
            ],
            "chosen": ["good", "yes"],
            "rejected": ["bad", "no"],
            REF_CHOSEN_COLUMN: [-3.0, -2.0],
            REF_REJECTED_COLUMN: [-4.0, -3.0],
        }
    ).to_parquet(path, index=False)


def _write_reference_metadata(
    parquet,
    tokenizer,
    *,
    reference_model_revision=None,
    max_length=128,
    apply_chat_template_kwargs=None,
):
    model = parquet.parent / "reference-model"
    if not model.exists():
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "tokenizer_config.json").write_text('{"chat_template":"fixture"}')
        (model / "tokenizer.json").write_text("{}")
        # A constructed load-input inventory: these bytes are never loaded as a model.
        (model / "model.safetensors").write_bytes(b"reference-weights-v1")
    metadata = build_reference_metadata(
        pd.read_parquet(parquet),
        tokenizer=tokenizer,
        reference_model_path=str(parquet.parent / "reference-model"),
        reference_model_revision=reference_model_revision,
        max_length=max_length,
        truncation="right",
        prompt_key="prompt",
        chosen_key="chosen",
        rejected_key="rejected",
        apply_chat_template_kwargs=apply_chat_template_kwargs or {},
    )
    reference_metadata_path(parquet).write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


def test_dpo_token_ids_accept_transformers_batch_encoding():
    from transformers.tokenization_utils_base import BatchEncoding

    assert PairedPreferenceDataset._token_ids(BatchEncoding({"input_ids": [1, 2]})) == [1, 2]
    assert PairedPreferenceDataset._token_ids(
        BatchEncoding({"input_ids": torch.tensor([[1, 2]])})
    ) == [1, 2]


def test_tokenizer_fingerprint_ignores_load_path_but_tracks_semantics():
    tokenizer = SimpleNamespace(
        name_or_path="original/model",
        chat_template="template-a",
        vocab_size=3,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        get_vocab=lambda: {"<bos>": 0, "<eos>": 1, "<pad>": 2},
    )
    relocated = SimpleNamespace(**{**vars(tokenizer), "name_or_path": "checkpoint/model"})
    changed_template = SimpleNamespace(**{**vars(tokenizer), "chat_template": "template-b"})
    changed_vocab = SimpleNamespace(
        **{
            **vars(tokenizer),
            "get_vocab": lambda: {"<bos>": 0, "<eos>": 2, "<pad>": 1},
        }
    )

    assert tokenizer_fingerprint(relocated) == tokenizer_fingerprint(tokenizer)
    assert tokenizer_fingerprint(changed_template) != tokenizer_fingerprint(tokenizer)
    assert tokenizer_fingerprint(changed_vocab) != tokenizer_fingerprint(tokenizer)


def test_preference_dataset_and_collator_preserve_adjacent_pairs(tmp_path):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    dataset = PairedPreferenceDataset(
        parquet_files=str(parquet),
        tokenizer=FakeChatTokenizer(),
        config={
            "pad_mode": "no_padding",
            "max_length": 128,
            "truncation": "error",
            "require_reference_logps": True,
        },
    )

    first = dataset[0]
    assert first["chosen"]["loss_mask"].sum() > 0
    assert first["chosen"]["loss_mask"][0] == 0

    batch = PairedPreferenceCollator()([dataset[0], dataset[1]])
    assert batch["input_ids"].is_nested
    assert batch["input_ids"].shape[0] == 4
    assert batch["pair_id"].tolist() == [0, 0, 1, 1]
    assert batch["is_chosen"].tolist() == [True, False, True, False]
    torch.testing.assert_close(batch["reference_logp"], torch.tensor([-3.0, -4.0, -2.0, -3.0]))


def test_reference_logp_oracle_uses_completion_tokens_only():
    logits = torch.zeros(1, 4, 3)
    input_ids = torch.tensor([[0, 1, 2, 1]])
    loss_mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.bool)

    actual = completion_logps_from_logits(logits, input_ids, loss_mask)

    # Uniform logits and two completion labels -> 2 * log(1/3).
    expected = 2.0 * torch.log(torch.tensor(1.0 / 3.0))
    torch.testing.assert_close(actual, expected.unsqueeze(0))


def test_reference_metadata_mismatch_fails_loud(tmp_path):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer, max_length=64)

    with pytest.raises(ValueError, match="max_length"):
        PairedPreferenceDataset(
            parquet_files=str(parquet),
            tokenizer=tokenizer,
            config={
                "pad_mode": "no_padding",
                "max_length": 128,
                "truncation": "right",
                "require_reference_logps": True,
                "validate_reference_metadata": True,
                "reference_model_path": str(parquet.parent / "reference-model"),
            },
        )


def test_matching_reference_metadata_is_accepted(tmp_path):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer, reference_model_revision="rev-a")

    dataset = PairedPreferenceDataset(
        parquet_files=str(parquet),
        tokenizer=tokenizer,
        config={
            "pad_mode": "no_padding",
            "max_length": 128,
            "truncation": "right",
            "require_reference_logps": True,
            "validate_reference_metadata": True,
            "reference_model_path": str(parquet.parent / "reference-model"),
            "reference_model_revision": "rev-a",
        },
    )

    assert len(dataset) == 2


def test_stale_reference_metadata_schema_is_rejected(tmp_path):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer)
    metadata_path = reference_metadata_path(parquet)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["schema_version"] -= 1
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        PairedPreferenceDataset(
            parquet_files=str(parquet),
            tokenizer=tokenizer,
            config={
                "pad_mode": "no_padding",
                "max_length": 128,
                "truncation": "right",
                "require_reference_logps": True,
                "validate_reference_metadata": True,
                "reference_model_path": str(parquet.parent / "reference-model"),
            },
        )


@pytest.mark.parametrize(
    ("changed_column", "changed_value"),
    [
        ("chosen", "changed-after-reference-precompute"),
        (REF_CHOSEN_COLUMN, -999.0),
    ],
)
def test_reference_metadata_rejects_changed_cache_content(
    tmp_path,
    changed_column,
    changed_value,
):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer)
    dataframe = pd.read_parquet(parquet)
    dataframe.loc[0, changed_column] = changed_value
    dataframe.to_parquet(parquet, index=False)

    with pytest.raises(ValueError, match="dataset_fingerprint"):
        PairedPreferenceDataset(
            parquet_files=str(parquet),
            tokenizer=tokenizer,
            config={
                "pad_mode": "no_padding",
                "max_length": 128,
                "truncation": "right",
                "require_reference_logps": True,
                "validate_reference_metadata": True,
                "reference_model_path": str(parquet.parent / "reference-model"),
            },
        )


@pytest.mark.parametrize(
    ("config_override", "error_key"),
    [
        ({"reference_model_revision": "rev-b"}, "reference_model_revision"),
        ({"apply_chat_template_kwargs": {"enable_thinking": False}}, "apply_chat_template_kwargs"),
    ],
)
def test_reference_metadata_rejects_changed_preprocessing_contract(
    tmp_path,
    config_override,
    error_key,
):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer, reference_model_revision="rev-a")
    config = {
        "pad_mode": "no_padding",
        "max_length": 128,
        "truncation": "right",
        "require_reference_logps": True,
        "validate_reference_metadata": True,
        "reference_model_path": str(parquet.parent / "reference-model"),
        "reference_model_revision": "rev-a",
    }
    config.update(config_override)

    with pytest.raises(ValueError, match=error_key):
        PairedPreferenceDataset(
            parquet_files=str(parquet),
            tokenizer=tokenizer,
            config=config,
        )


def test_reference_cache_rejects_weights_changed_at_the_same_path(tmp_path):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer)
    model = parquet.parent / "reference-model"
    (model / "model.safetensors").write_bytes(b"reference-weights-v2")

    with pytest.raises(ValueError, match="reference_model_identity"):
        PairedPreferenceDataset(
            parquet_files=str(parquet),
            tokenizer=tokenizer,
            config={
                "pad_mode": "no_padding",
                "max_length": 128,
                "truncation": "right",
                "require_reference_logps": True,
                "validate_reference_metadata": True,
                "reference_model_path": str(model),
            },
        )


def test_reference_cache_rejects_missing_content_identity(tmp_path):
    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer)
    metadata_path = reference_metadata_path(parquet)
    metadata = json.loads(metadata_path.read_text())
    del metadata["reference_model_identity"]
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="reference_model_identity"):
        PairedPreferenceDataset(
            parquet_files=str(parquet),
            tokenizer=tokenizer,
            config={
                "pad_mode": "no_padding",
                "max_length": 128,
                "truncation": "right",
                "validate_reference_metadata": True,
                "reference_model_path": str(parquet.parent / "reference-model"),
            },
        )


@pytest.mark.parametrize("revision", [None, "main", "v1", "ab12"])
def test_remote_reference_requires_immutable_revision(revision):
    with pytest.raises(ValueError, match="immutable"):
        reference_model_identity("organization/reference", revision)


def test_remote_reference_identity_does_not_claim_local_content_attestation():
    revision = "abcde01234" * 4
    assert reference_model_identity("organization/reference", revision) == {
        "kind": "remote_revision",
        "model": "organization/reference",
        "revision": revision,
    }


@pytest.mark.parametrize(
    "mutation", [None, "weights", "preferences"], ids=["unchanged", "weights", "preferences"]
)
def test_reference_producer_binds_the_loaded_inputs(tmp_path, monkeypatch, mutation):
    """Constructed forward fixture runs the actual producer/cache-reader path."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from alphahebe.backends.verl.offline import prepare_dpo_reference

    parquet = tmp_path / "preferences.parquet"
    _write_preferences(parquet)
    tokenizer = FakeChatTokenizer()
    _write_reference_metadata(parquet, tokenizer)
    model_path = parquet.parent / "reference-model"
    output = tmp_path / "cached.parquet"
    options = dict(
        input_path=str(parquet),
        output_path=str(output),
        model_path=str(model_path),
        revision=None,
        batch_size=1,
        max_length=128,
        truncation="error",
        prompt_key="prompt",
        chosen_key="chosen",
        rejected_key="rejected",
        apply_chat_template_kwargs={},
        trust_remote_code=False,
        device="cpu",
    )

    class ReferenceModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, *, input_ids, attention_mask, use_cache):
            if mutation == "weights":
                (model_path / "model.safetensors").write_bytes(b"changed-during-forward")
            if mutation == "preferences":
                changed = pd.read_parquet(parquet)
                changed.loc[0, "chosen"] = "changed-longer-completion"
                changed.to_parquet(parquet, index=False)
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, tokenizer.vocab_size))

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **k: ReferenceModel())
    if mutation == "weights":
        with pytest.raises(ValueError, match="changed while computing"):
            prepare_dpo_reference.prepare_reference_cache(**options)
        assert not output.exists()
        assert not reference_metadata_path(output).exists()
    else:
        prepare_dpo_reference.prepare_reference_cache(**options)
        dataset = PairedPreferenceDataset(
            str(output),
            tokenizer,
            {
                "max_length": 128,
                "truncation": "error",
                "validate_reference_metadata": True,
                "reference_model_path": str(model_path),
            },
        )
        assert len(dataset) == 2
        # Uniform logits assign log(1 / vocab) to each of the original four
        # completion characters and EOS. The output must describe those tokens.
        expected_logp = (len("good") + 1) * torch.log(torch.tensor(1 / tokenizer.vocab_size))
        torch.testing.assert_close(torch.tensor(dataset[0][REF_CHOSEN_COLUMN]), expected_logp)
        assert pd.read_parquet(output).loc[0, "chosen"] == "good"
        if mutation == "preferences":
            assert pd.read_parquet(parquet).loc[0, "chosen"] == "changed-longer-completion"
            assert len(pd.read_parquet(parquet)) == len(dataset)
        assert json.loads(reference_metadata_path(output).read_text())["schema_version"] == 3
