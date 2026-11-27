"""Compare actual Qwen layer outputs and MoE choices on identical raw tokens."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.model_opt_methods.diagnostics._logprob_trace import read_layer


def analyze(reference_directory, observed_directory):
    reference_identity = json.loads((Path(reference_directory) / "identity.json").read_text())
    observed_identity = json.loads((Path(observed_directory) / "identity.json").read_text())
    if reference_identity != observed_identity:
        raise ValueError("Layer comparison requires identical tokens and checkpoint")
    rows = []
    for layer in range(40):
        reference = read_layer(reference_directory, layer)
        observed = read_layer(observed_directory, layer)
        if not np.array_equal(reference["positions"], observed["positions"]):
            raise ValueError("Trace position mismatch")
        changed = np.any(
            np.sort(reference["expert_ids"], axis=-1) != np.sort(observed["expert_ids"], axis=-1),
            axis=-1,
        )
        logits = reference["router_logits"]
        top = np.sort(logits, axis=-1)
        margins = top[:, -8] - top[:, -9]
        differences = {
            key: np.max(np.abs(reference[key] - observed[key]), axis=-1)
            for key in ("hidden", "router_logits")
        }
        examples = []
        for pos in np.flatnonzero(changed)[:20]:
            examples.append(
                {
                    "position": int(pos),
                    "reference_experts": reference["expert_ids"][pos].tolist(),
                    "observed_experts": observed["expert_ids"][pos].tolist(),
                    "reference_logit_margin_8_9": float(margins[pos]),
                    **{key + "_max_abs": float(value[pos]) for key, value in differences.items()},
                }
            )
        rows.append(
            {
                "layer": layer,
                "tokens": len(changed),
                "changed_expert_sets": int(changed.sum()),
                "first_changed_position": int(np.flatnonzero(changed)[0])
                if changed.any()
                else None,
                "examples": examples,
                **{key + "_max_abs": float(value.max()) for key, value in differences.items()},
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--observed", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    rows = analyze(args.reference, args.observed)
    with Path(args.output).open("x") as stream:
        json.dump({"arguments": vars(args), "layers": rows}, stream, indent=2)
    for row in rows:
        print({key: value for key, value in row.items() if key != "examples"}, flush=True)


if __name__ == "__main__":
    main()
