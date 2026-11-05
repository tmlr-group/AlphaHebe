"""Analyze retained GRPO boundaries without generating samples or updating weights.

The behavior-denominator losses are frozen-batch counterfactuals, not a replay
of the optimizer. Actual minibatch loss/clipping is reported separately from
verl's log, since the actor can change between minibatches within one round.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def compare(observed, reference, advantages, mask, *, clip_low, clip_high, dual_clip):
    """Token-mean vanilla/dual-clip PPO with a declared, frozen denominator."""
    if not (0 < clip_low < 1 and clip_high > 0 and dual_clip > 1):
        raise ValueError("invalid PPO clipping bounds")
    if not all(np.isfinite(x) for x in (clip_low, clip_high, dual_clip)):
        raise ValueError("nonfinite PPO clipping bounds")
    if not np.isin(mask, [0, 1]).all() or not np.any(mask):
        raise ValueError("response mask must be binary and nonempty")
    if any(value.shape != mask.shape for value in (observed, reference, advantages)):
        raise ValueError("logprobs, advantages and response mask must align")
    valid = mask.astype(bool)
    observed, reference, advantage = (
        value[valid].astype(np.float64) for value in (observed, reference, advantages)
    )
    if not all(np.isfinite(value).all() for value in (observed, reference, advantage)):
        raise ValueError("nonfinite trainable token evidence")
    delta = observed - reference
    absolute = np.abs(delta)
    # Match the pinned verl vanilla loss's log-ratio stabilization and dual clip.
    ratio = np.exp(np.clip(delta, -20, 20))
    unclipped = -advantage * ratio
    clipped = -advantage * np.clip(ratio, 1 - clip_low, 1 + clip_high)
    standard_loss = np.maximum(unclipped, clipped)
    dual_bound = -advantage * dual_clip
    loss = np.where(advantage < 0, np.minimum(dual_bound, standard_loss), standard_loss)
    unit_ratio_loss = -advantage
    return {
        "tokens": int(valid.sum()),
        "abs_logprob": {
            "mean": float(absolute.mean()),
            "max": float(absolute.max()),
            "quantiles": dict(
                zip(
                    ("p50", "p90", "p99", "p999"),
                    np.quantile(absolute, [0.5, 0.9, 0.99, 0.999]).tolist(),
                    strict=True,
                )
            ),
            "over_005": int((absolute > 0.05).sum()),
            "fraction_over_005": float((absolute > 0.05).mean()),
        },
        "ratio": {
            "min": float(ratio.min()),
            "max": float(ratio.max()),
            "outside_clip_interval": int(((ratio < 1 - clip_low) | (ratio > 1 + clip_high)).sum()),
            "log_ratio_stabilized_tokens": int((np.abs(delta) > 20).sum()),
        },
        "surrogate": {
            "clip_active_tokens": int((clipped > unclipped).sum()),
            "clip_active_fraction": float((clipped > unclipped).mean()),
            "dual_clip_active_tokens": int(((standard_loss > dual_bound) & (advantage < 0)).sum()),
            "loss": float(loss.mean()),
            "unit_ratio_loss": float(unit_ratio_loss.mean()),
            "loss_change_from_unit_ratio": float((loss - unit_ratio_loss).mean()),
            "mean_abs_token_loss_change": float(np.abs(loss - unit_ratio_loss).mean()),
            "max_abs_token_loss_change": float(np.abs(loss - unit_ratio_loss).max()),
        },
    }


def analyze(directory):
    directory = Path(directory)
    config_path = directory / "resolved-config.yaml"
    config = yaml.safe_load(config_path.read_text())
    actor = config["actor_rollout_ref"]["actor"]
    correction = config["algorithm"]["rollout_correction"]
    if (
        actor["policy_loss"]["loss_mode"] != "vanilla"
        or actor["loss_agg_mode"] != "token-mean"
        or correction["bypass_mode"]
        or correction["rollout_is"] is not None
        or correction["rollout_rs"] is not None
    ):
        raise ValueError("analysis requires token-mean vanilla PPO without rollout correction")
    bounds = {
        "clip_low": actor.get("clip_ratio_low"),
        "clip_high": actor.get("clip_ratio_high"),
        "dual_clip": actor["clip_ratio_c"],
    }
    for name in ("clip_low", "clip_high"):
        if bounds[name] is None:
            bounds[name] = actor["clip_ratio"]
    metrics_path = directory / "native-metrics.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    files = [config_path, metrics_path]
    rounds = []
    for path in sorted(directory.glob("numeric-step-*.npz")):
        step = int(path.stem.rsplit("-", 1)[1])
        logged = [row["data"] for row in metrics if row["step"] == step]
        if len(logged) != 1:
            raise ValueError(f"step {step} must have exactly one completed metrics record")
        files.append(path)
        with np.load(path, allow_pickle=False) as batch:
            comparisons = {
                name: compare(
                    batch[key],
                    batch["rollout_log_probs"],
                    batch["advantages"],
                    batch["response_mask"],
                    **bounds,
                )
                for name, key in (
                    ("unreplayed", "unreplayed_log_probs"),
                    ("replayed", "old_log_probs"),
                )
            }
        routes = sorted((directory / "sampling" / f"step-{step}").rglob("*.routes.npy"))
        rounds.append(
            {
                "step": step,
                "behavior_denominator_counterfactual": comparisons,
                "actual_logged_actor_metrics": {
                    k: v for k, v in logged[0].items() if k.startswith("actor/")
                },
                "route_artifact_files": len(routes),
                "route_artifact_bytes": sum(p.stat().st_size for p in routes),
            }
        )
    if not rounds:
        raise ValueError("no numeric-step evidence")
    return {
        "schema": "alphahebe.grpo-boundary-analysis.v1",
        "scope": "frozen pre-update batches; not a counterfactual training run",
        "arithmetic": "float64 analysis of saved logprobs; verl training uses float32",
        "clipping": bounds,
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "rounds": rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.native)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
