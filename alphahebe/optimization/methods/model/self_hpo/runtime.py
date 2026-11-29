"""Read attested Self-HPO training batches through existing receipt ports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from alphacore.json_codec import canonical_json_bytes as canonical_bytes

from alphahebe.optimization.lifecycle.contracts.sampling import TrainingBatch


def read_training_batches(request, result, *, trainer_identity):
    """Read GRPO batches authenticated by the existing training-receipt.v2 port.

    No trainer method beyond ModelTrainer.train/public_identity is required.
    The caller supplies the trainer identity used for that P-step, including its
    selected harness and training envelope. No evaluation batch is substituted.
    """
    if request.algorithm != "grpo":
        raise ValueError("Self-HPO training observations require GRPO")
    if trainer_identity.get("interface") != "alphahebe.training-job.v2":
        raise ValueError("Self-HPO requires the public training-job.v2 evidence contract")
    result.resolve(request)
    root = Path(result.receipt_path).parent
    receipt = json.loads(Path(result.receipt_path).read_bytes())
    if (
        receipt.get("schema") != "alphahebe.training-receipt.v2"
        or receipt.get("status") != "complete"
        or receipt.get("request_digest") != request.digest
        or canonical_bytes(receipt.get("checkpoints"))
        != canonical_bytes([asdict(item) for item in result.checkpoints])
        or canonical_bytes(receipt.get("retained_files"))
        != canonical_bytes([asdict(item) for item in result.retained_files])
    ):
        raise ValueError("training receipt differs from its published result/request")
    for key, expected in (
        ("training_identity", trainer_identity["training"]),
        ("harness_digest", trainer_identity["harness_digest"]),
        ("training_data_digests", result.provenance.get("training_data_digests")),
    ):
        if expected is None or any(
            canonical_bytes(value.get(key)) != canonical_bytes(expected)
            for value in (receipt, result.provenance)
        ):
            raise ValueError("training evidence belongs to a different envelope/harness/data")

    retained = {item.path: item for item in result.retained_files}
    if len(retained) != len(result.retained_files):
        raise ValueError("training receipt contains duplicate retained paths")

    def read(name):
        if name not in retained:
            raise ValueError(f"training receipt does not retain {name}")
        content = (root / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != retained[name].sha256:
            raise ValueError("training evidence changed after receipt verification")
        return json.loads(content)

    native = read("native/result.json")
    if (
        native.get("status") != "complete"
        or native.get("algorithm") != "grpo"
        or native.get("completed_steps") != request.total_steps
        or native.get("parent_policy") != asdict(request.checkpoint.policy)
        or len(native.get("rounds", ())) != request.total_steps
        or [item.step for item in result.checkpoints] != list(range(1, request.total_steps + 1))
    ):
        raise ValueError("native result does not complete the bound GRPO steps")
    policies = [request.checkpoint.policy] + [item.checkpoint.policy for item in result.checkpoints]
    batches, digests = [], []
    for step, summary in enumerate(native["rounds"], 1):
        prefix = f"native/sampling/step-{step}"
        batch_name = f"{prefix}/batch.json"
        batch = TrainingBatch.from_dict(read(batch_name))
        batch.validate_for("grpo")
        if batch.plan != replace(
            request.sampling,
            round_id=f"{request.sampling.round_id}-{step}",
            policy=policies[step - 1],
        ):
            raise ValueError("P-step batch differs from its trained policy/tasks/sampling plan")
        if (
            summary != read(f"{prefix}/identity.json")
            or summary.get("step") != step
            or summary.get("policy") != asdict(policies[step - 1])
            or summary.get("batch_sha256") != retained[batch_name].sha256
        ):
            raise ValueError("native step identity differs from its retained training batch")
        batches.append(batch)
        digests.append(retained[batch_name].sha256)
    if digests != list(result.provenance["training_data_digests"]):
        raise ValueError("training batches differ from receipt data identities")
    return tuple(batches)
