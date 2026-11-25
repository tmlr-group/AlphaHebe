"""Verify checkpoint byte identities and numerical deltas independently on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def maximum_delta(before, after):
    left, right = load_file(before), load_file(after)
    assert left.keys() == right.keys()
    return max((left[key] - right[key]).abs().max().item() for key in left)


def verify_steps(initial, directory, records, stem, check_delta=True):
    prior = initial
    deltas = []
    for i, entry in enumerate(records):
        checkpoint = directory / f"{stem(i)}.safetensors"
        assert digest(checkpoint) == entry["sha256"]
        assert digest(prior) == entry.get("input_sha256", digest(prior))
        delta = maximum_delta(prior, checkpoint)
        assert delta > 0 and entry["reload_logit_error"] == 0
        if check_delta:
            assert delta == entry["weight_delta_max"]
        deltas.append(delta)
        prior = checkpoint
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for method in ("rewardflow", "opd", "dpo"):
        parser.add_argument(f"--{method}", type=Path, required=True)
    args = parser.parse_args()
    evidence = {}
    for method, directory in vars(args).items():
        report = json.loads((directory / "report.json").read_text())
        initial = directory / "initial.safetensors"
        assert digest(initial) == report["initial_sha256"]
        assert report["device"] == "Device(gpu, 0)"
        result = report["result"]
        if method == "rewardflow":
            evidence[method] = {
                name: verify_steps(initial, directory / name, records, lambda i: f"step-{i}")
                for name, records in result.items()
            }
        elif method == "opd":
            assert digest(directory / "teacher.safetensors") == result["teacher_sha256"]
            evidence[method] = {
                name: verify_steps(
                    initial,
                    directory / name,
                    records,
                    lambda i: f"step-{i}",
                    check_delta=False,
                )
                for name, records in result["arms"].items()
            }
            for records in result["arms"].values():
                assert len(records) == 3
                for record in records:
                    assert len(record["optimizer_updates"]) == 2 and record["masked_tokens"] > 0
                    assert all(update["gradient_l2"] > 0 for update in record["optimizer_updates"])
        else:
            evidence[method] = verify_steps(
                initial, directory, result["dpo_updates"], lambda i: f"dpo-step-{i + 1}"
            )
            handoff = result["sft_handoff"]
            verify_steps(
                directory / "dpo-step-3.safetensors",
                directory,
                [handoff],
                lambda _: "downstream-sft",
            )
    print(json.dumps(evidence, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
