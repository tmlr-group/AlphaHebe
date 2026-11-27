"""Deterministic local checkpoint construction for backend contract tests."""

from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from alphahebe.integrations.bindings.huggingface import capture_checkpoint


def create_tiny_checkpoint(directory: Path, *, hidden_size=32, num_attention_heads=4):
    """Deterministically initialized tiny model and tokenizer, no hub access."""
    torch.manual_seed(19)
    vocabulary = {
        token: index
        for index, token in enumerate(
            [
                "<pad>",
                "<unk>",
                "<eos>",
                "user",
                "assistant",
                "system",
                "red",
                "blue",
                "choose",
                "color",
            ]
        )
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        chat_template=(
            "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}"
            "{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocabulary),
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=1,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=2,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=None,
            tie_word_embeddings=False,
        )
    )
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    return capture_checkpoint(directory)
