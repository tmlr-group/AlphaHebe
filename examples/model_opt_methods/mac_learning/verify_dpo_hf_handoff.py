"""Publish the tiny MLX DPO checkpoint as Hugging Face weights and run Hebe Metal SFT."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from alphahebe.backends.huggingface.sft import run_request
from alphahebe.integrations.bindings.huggingface import capture_checkpoint, load_checkpoint
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection


def verify_handoff(source, output):
    report = json.loads((source / "report.json").read_text())
    dataset_path = source / "preferences.json"
    dataset = json.loads(dataset_path.read_text())
    final_update = report["result"]["dpo_updates"][-1]
    weights = source / "dpo-step-3.safetensors"
    input_digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if (
        input_digest != final_update["sha256"]
        or hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        != report["result"]["dataset_sha256"]
    ):
        raise ValueError("DPO checkpoint or training rows differ from the run report")

    output.mkdir(mode=0o700, parents=True)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=15,
            pad_token_id=0,
        )
    )
    state = load_file(weights)
    model.load_state_dict({**state, "lm_head.weight": state["model.embed_tokens.weight"]})
    bundle = output / "dpo-hf"
    model.save_pretrained(bundle, safe_serialization=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(16)}, unk_token="0")),
        pad_token="0",
        eos_token="15",
        unk_token="0",
        chat_template=("{% for message in messages %}{{ message['content'] }}{% endfor %}"),
    )
    tokenizer.save_pretrained(bundle)
    checkpoint = capture_checkpoint(bundle)
    checkpoint.verify()
    restored, _ = load_checkpoint(checkpoint)
    for key, value in state.items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)

    count = dataset["train_pairs"]
    plan = SamplingPlan(
        "dpo-handoff",
        checkpoint.policy,
        tuple(f"pair-{i}" for i in range(count)),
        1,
        2,
        1.0,
        54,
    )
    samples = []
    for index, task in enumerate(plan.task_ids):
        tokens = dataset["token_ids"][index * 2]
        mask = dataset["masks"][index * 2]
        start, end = mask.index(1), len(mask) - mask[::-1].index(1)
        turn = TokenTurn(tuple(tokens[:start]), tuple(tokens[start:end]), tuple(mask[start:end]))
        samples.append(
            TrainingSample(plan.round_id, task, 0, checkpoint.policy, (turn,), 1.0, True)
        )
    source_batch = TrainingBatch(plan, tuple(samples))
    batch = SFTDataset(source_batch, SFTSelection("all_valid"), report["result"]["dataset_sha256"])
    batch_path = output / "authorized-data.json"
    batch_bytes = json.dumps(batch.to_dict(), allow_nan=False).encode()
    batch_path.write_bytes(batch_bytes)
    result = run_request(
        {
            "checkpoint": asdict(checkpoint),
            "batch_path": str(batch_path),
            "batch_sha256": hashlib.sha256(batch_bytes).hexdigest(),
            "output_dir": str(output / "sft"),
            "total_steps": 2,
            "learning_rate": 0.001,
            "max_sequence_length": 16,
            "seed": 54,
            "lora": None,
        }
    )
    trained_checkpoint = capture_checkpoint(output / "sft/checkpoint")
    trained_checkpoint.verify()
    trained, _ = load_checkpoint(trained_checkpoint)
    delta = max(
        (trained.state_dict()[key] - value).abs().max().item() for key, value in state.items()
    )
    assert delta > 0 and result["runtime"]["device"] == "mps"
    assert result["source_policy"] == asdict(checkpoint.policy)
    summary = {
        "dpo_mlx_sha256": input_digest,
        "dpo_hf_weights_digest": checkpoint.policy.weights_digest,
        "sft_hf_weights_digest": trained_checkpoint.policy.weights_digest,
        "sft_updates": result["completed_steps"],
        "sft_losses": result["losses"],
        "maximum_weight_delta": delta,
        "runtime": result["runtime"],
    }
    (output / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dpo_output", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_handoff(args.dpo_output.resolve(), args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
