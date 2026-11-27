"""Offline CPU Diana → selection → native SFT dataset smoke (no weight updates).

    python examples/model_opt_methods/verify_selection.py /absolute/new/output

Uses a real tiny local model and Diana Runner/scorer. The separate multi-turn
mask tests use constructed fixtures and are not external agent training evidence.
"""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from verify_sampling import create_tiny_checkpoint

from alphahebe.backends.verl.offline.sft_dataset import NativeTokenDataset
from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.diana.training.batch_sampling import DianaTrainingSampler
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection


def main():
    output = Path(sys.argv[1]).absolute()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    checkpoint = create_tiny_checkpoint(output / "baseline")
    harness = ModelHarnessConfig("hebe_local_model", config={"system_prompt": "choose color"})
    training = harness.envelope(
        EvaluationEnvelope(
            {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "task_retries": 0,
                "benchmark_config": {
                    "problems": [
                        {"id": "red-task", "problem": "choose red", "answer": "red"},
                        {"id": "blue-task", "problem": "choose blue", "answer": "blue"},
                    ]
                },
            },
            timeout_seconds=180,
        )
    )
    plan = SamplingPlan(
        "selection-smoke", checkpoint.policy, ("red-task", "blue-task"), 3, 4, 1.0, 23
    )
    batch = DianaTrainingSampler(output / "sampling", training).sample(
        DianaAgentConfigCodec().dump(harness.bind(checkpoint, device="cpu")), plan, algorithm="sft"
    )
    dataset = SFTDataset(
        batch,
        SFTSelection("all_valid", top_k_per_task=1),
        hashlib.sha256(canonical_bytes(training.public_identity())).hexdigest(),
    )
    dataset.require_trainable()
    (output / "source-batch.json").write_bytes(canonical_bytes(batch.to_dict()))
    (output / "selection.json").write_bytes(canonical_bytes(dataset.manifest))
    path = output / "selected-dataset.json"
    path.write_bytes(canonical_bytes(dataset.to_dict()))
    assert SFTDataset.from_dict(json.loads(path.read_text())) == dataset
    _, tokenizer = load_checkpoint(checkpoint)
    rows = NativeTokenDataset(
        str(path),
        tokenizer,
        SimpleNamespace(pad_mode="no_padding", truncation="error", max_length=64),
    )
    assert len(batch.samples) == 6 and len(dataset.samples) == 2 and len(rows) == 2
    assert sum(item["reason"] == "outside_top_k" for item in dataset.decisions) == 4
    for row, sample in zip(rows, dataset.samples, strict=True):
        turn = sample.turns[0]
        assert row["input_ids"].tolist() == list(turn.prompt_token_ids + turn.response_token_ids)
        assert row["loss_mask"].tolist() == [0] * len(turn.prompt_token_ids) + list(
            turn.response_mask
        )
    report = {
        "status": "passed",
        "sampled": 6,
        "selected": 2,
        "sft_rows": len(rows),
        "harness_digest": harness.digest,
        "selected_digest": dataset.manifest["selected_digest"],
        "weight_updates_tested": False,
    }
    (output / "evidence.json").write_bytes(canonical_bytes(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
