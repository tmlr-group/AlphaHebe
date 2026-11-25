"""Independently verify CoDaPO rollouts and saved weight deltas on the CPU."""

import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    report = json.loads((run / "report.json").read_text())
    trace = json.loads((run / "rollouts.json").read_text())
    names = ("initial.safetensors", "after-step-0.safetensors", "after-step-1.safetensors")
    paths = [run / name for name in names]
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    assert len(set(hashes)) == 3 and hashes[0] == report["initial_sha256"]
    checkpoints = [load_file(path) for path in paths]
    results = []
    for index, (step, capture) in enumerate(zip(report["steps"], trace["steps"], strict=True)):
        before, after = checkpoints[index : index + 2]
        assert before.keys() == after.keys()
        deltas = [(after[name] - weight).abs() for name, weight in before.items()]
        max_delta = max(delta.max().item() for delta in deltas)
        changed_tensors = sum(bool(delta.any()) for delta in deltas)
        assert max_delta == step["max_abs_weight_delta"] > 0
        assert changed_tensors == step["changed_parameter_tensors"] > 0
        assert step["input_sha256"] == capture["input_sha256"] == hashes[index]
        assert step["output_sha256"] == hashes[index + 1]
        assert step["checkpoint_reload_max_abs_logit_error"] == 0
        rows = capture["rows"]
        assert len(rows) == report["group_size"] * len(step["dispatch"])
        assert len({(row["group"], row["sample_index"]) for row in rows}) == len(rows)
        assert {row["task"] for row in rows} == set(step["dispatch"])
        assert all(
            row["success"] == (row["response_tokens"] == [row["expected_token"]]) for row in rows
        )
        results.append(
            {
                "step": index,
                "sampled_rows": len(rows),
                "distinct_questions": len(set(step["dispatch"])),
                "max_abs_weight_delta": max_delta,
                "changed_parameter_tensors": changed_tensors,
                "input_sha256": hashes[index],
                "output_sha256": hashes[index + 1],
            }
        )
    even, odd = report["steps"]
    assert set(odd["dispatch"]) == set(even["selected"]) < set(even["dispatch"])
    assert odd["episode/codapo_reorganized_count"] == len(odd["dispatch"])
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
