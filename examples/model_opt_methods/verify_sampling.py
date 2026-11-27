"""Offline native Diana sampling smoke; this does NOT test weight updates.

Run in the isolated model environment with the installed Hebe and pinned Diana:
    python examples/model_opt_methods/verify_sampling.py /absolute/new/output-directory
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from alphahebe.integrations.bindings.huggingface import capture_checkpoint, load_checkpoint
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.diana.training.batch_sampling import DianaTrainingSampler
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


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


def main():
    output = Path(sys.argv[1]).absolute()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = create_tiny_checkpoint(output / "baseline")
    plan = SamplingPlan(
        "native-sampling", checkpoint.policy, ("task-red", "task-blue"), 3, 4, 0.9, 23
    )
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "task_retries": 0,
            "benchmark_config": {
                "problems": [
                    {"id": "task-red", "problem": "choose red", "answer": "red"},
                    {"id": "task-blue", "problem": "choose blue", "answer": "blue"},
                ]
            },
        },
        imports=("alphahebe.integrations.diana.models.harness",),
        timeout_seconds=180,
    )
    payload = DianaAgentConfigCodec().dump(
        {
            "name": "hebe_local_model",
            "version": "1",
            "config": {"checkpoint": asdict(checkpoint)},
        }
    )
    sampler = DianaTrainingSampler(output / "private", envelope)
    batch = sampler.sample(payload, plan, algorithm="grpo")
    repeated = sampler.sample(payload, plan, algorithm="grpo")
    assert batch == repeated, "sample-local seeds did not reproduce native tokens/rewards"
    model, _ = load_checkpoint(checkpoint)
    errors = []
    with torch.inference_mode():
        for sample in batch.samples:
            for turn in sample.turns:
                context = list(turn.prompt_token_ids)
                for token, behavior in zip(
                    turn.response_token_ids, turn.behavior_log_probs, strict=True
                ):
                    ids = torch.tensor([context], dtype=torch.long)
                    logits = model(
                        ids, attention_mask=torch.ones_like(ids), use_cache=False
                    ).logits[0, -1]
                    recomputed = torch.log_softmax(logits.float() / plan.temperature, -1)[
                        token
                    ].item()
                    errors.append(abs(recomputed - behavior))
                    context.append(token)
    assert max(errors) < 1e-6, "native captured probabilities differ from actual model distribution"
    report = {
        "status": "passed",
        "scope": "native Diana sampling only; no training update",
        "samples": len(batch.samples),
        "tokens": len(errors),
        "maximum_logprob_error": max(errors),
        "repeated_sampling_identical": True,
        "checkpoint_policy": asdict(checkpoint.policy),
        "checkpoint": asdict(checkpoint),
        "torch": torch.__version__,
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps({key: value for key, value in report.items() if key != "checkpoint"}, indent=2)
    )


if __name__ == "__main__":
    main()
