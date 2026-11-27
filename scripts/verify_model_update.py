#!/usr/bin/env python
"""Verify that a model-arm export is a reloadable, numerically changed full model.

Use the installed AlphaHebe when available, falling back to the adjacent
checkout for standalone source use.

The verifier deliberately compares one safetensors tensor at a time. It can
therefore inspect a sharded checkpoint without assembling a second full state
dict in memory. By default it also performs AlphaHebe's complete Transformers
reload; use ``--skip-full-reload`` only for diagnostics, never for acceptance.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path, PurePosixPath

if find_spec("alphahebe") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphahebe._internal.json_file import write_json  # noqa: E402
from alphahebe.integrations.bindings.huggingface import load_checkpoint  # noqa: E402
from alphahebe.runs.models import load_exported_model  # noqa: E402


def _read_object(path: Path, label: str) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def select_candidate(run_directory: Path) -> tuple[dict, str, Path]:
    """Choose the trained model, including a candidate rejected by the gate."""
    summary = _read_object(run_directory / "summary.json", "run summary")
    if summary.get("algorithm") not in {"sft", "grpo"}:
        raise ValueError("run summary is not an SFT or GRPO model arm")
    artifacts = summary.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("run summary has no artifacts mapping")
    key = "exported_candidate" if artifacts.get("exported_candidate") else "exported_model"
    configured = artifacts.get(key)
    if not isinstance(configured, str) or not configured:
        raise ValueError(f"run summary does not name {key}")
    selected = Path(configured)
    if not selected.is_absolute():
        selected = run_directory / selected
    selected = selected.resolve()
    if not selected.is_dir():
        raise ValueError(f"selected export is not a directory: {selected}")
    return summary, key, selected


def _safe_shard_name(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("safetensors index shard names must be strings")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or str(path) != value
        or not value.endswith(".safetensors")
    ):
        raise ValueError(f"unsafe safetensors shard name: {value!r}")
    return value


def weight_layout(directory: Path) -> dict[str, str]:
    """Return tensor-to-shard bindings without loading model tensors."""
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        index = _read_object(index_path, "safetensors index")
        raw = index.get("weight_map")
        if not isinstance(raw, dict) or not raw:
            raise ValueError("safetensors index has no non-empty weight_map")
        layout = {}
        for tensor_name, shard_name in raw.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise ValueError("safetensors tensor names must be non-empty strings")
            layout[tensor_name] = _safe_shard_name(shard_name)
    else:
        shard_name = "model.safetensors"
        shard = directory / shard_name
        if not shard.is_file():
            raise ValueError(f"checkpoint has no full safetensors weights: {directory}")
        from safetensors import safe_open

        with safe_open(shard, framework="pt", device="cpu") as source:
            layout = {name: shard_name for name in source.keys()}
    if index_path.is_file():
        from safetensors import safe_open

        shard_keys: dict[str, set[str]] = defaultdict(set)
        for name, shard_name in layout.items():
            shard_keys[shard_name].add(name)
        for shard_name, names in shard_keys.items():
            shard = directory / shard_name
            if not shard.is_file():
                raise ValueError(f"safetensors index references a missing shard: {shard_name}")
            with safe_open(shard, framework="pt", device="cpu") as source:
                if set(source.keys()) != names:
                    raise ValueError(f"safetensors index does not match shard keys: {shard_name}")
    return layout


def _max_abs_difference(left, right, *, chunk_elements: int = 1_048_576) -> float | None:
    import torch

    if not (torch.is_floating_point(left) or torch.is_complex(left)):
        return None
    left_flat = left.reshape(-1)
    right_flat = right.reshape(-1)
    maximum = 0.0
    for start in range(0, left_flat.numel(), chunk_elements):
        stop = min(start + chunk_elements, left_flat.numel())
        dtype = torch.complex128 if torch.is_complex(left) else torch.float64
        delta = (left_flat[start:stop].to(dtype) - right_flat[start:stop].to(dtype)).abs().max()
        difference = float(delta.item())
        if not math.isfinite(difference):
            raise ValueError("checkpoint comparison encountered non-finite weights or differences")
        maximum = max(maximum, difference)
    return maximum


def compare_checkpoints(baseline: Path, candidate: Path) -> dict:
    """Stream over matching safetensors and prove at least one value changed."""
    baseline_layout = weight_layout(baseline)
    candidate_layout = weight_layout(candidate)
    residue = sorted(
        name
        for name in candidate_layout
        if "lora_" in name.lower() or "base_model." in name.lower()
    )
    if residue:
        raise ValueError(f"candidate contains adapter residue: {residue[:5]}")
    baseline_names, candidate_names = set(baseline_layout), set(candidate_layout)
    if baseline_names != candidate_names:
        missing = sorted(baseline_names - candidate_names)[:5]
        added = sorted(candidate_names - baseline_names)[:5]
        raise ValueError(f"candidate tensor layout changed; missing={missing}, added={added}")

    from safetensors import safe_open

    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for name in sorted(baseline_names):
        groups[(baseline_layout[name], candidate_layout[name])].append(name)

    changed: list[dict] = []
    changed_count = 0
    tensor_count = 0
    element_count = 0
    global_maximum = 0.0
    for (baseline_shard, candidate_shard), names in sorted(groups.items()):
        with (
            safe_open(baseline / baseline_shard, framework="pt", device="cpu") as before,
            safe_open(candidate / candidate_shard, framework="pt", device="cpu") as after,
        ):
            for name in names:
                left, right = before.get_tensor(name), after.get_tensor(name)
                if left.shape != right.shape or left.dtype != right.dtype:
                    raise ValueError(
                        f"tensor metadata changed for {name}: "
                        f"{tuple(left.shape)}/{left.dtype} != {tuple(right.shape)}/{right.dtype}"
                    )
                tensor_count += 1
                element_count += left.numel()
                maximum = _max_abs_difference(left, right)
                if maximum == 0 or (maximum is None and left.equal(right)):
                    continue
                changed_count += 1
                if maximum is not None:
                    global_maximum = max(global_maximum, maximum)
                if len(changed) < 32:
                    changed.append(
                        {
                            "name": name,
                            "shape": list(left.shape),
                            "dtype": str(left.dtype),
                            "max_abs_difference": maximum,
                        }
                    )
    if not changed_count:
        raise ValueError("candidate has no numerical tensor changes from the baseline")
    return {
        "tensor_count": tensor_count,
        "element_count": element_count,
        "changed_tensor_count": changed_count,
        "changed_tensor_examples": changed,
        "changed_examples_truncated": changed_count > len(changed),
        "max_abs_difference": global_maximum,
        "adapter_residue_absent": True,
        "tensor_layout_matches": True,
    }


def verify(
    baseline: Path,
    run_directory: Path,
    *,
    full_reload: bool,
    reload_device: str,
) -> dict:
    summary, export_key, export_directory = select_candidate(run_directory)
    exported = load_exported_model(export_directory)
    candidate = Path(exported.directory)
    comparison = compare_checkpoints(baseline, candidate)
    reload_evidence: dict = {"performed": False}
    if full_reload:
        model, tokenizer = load_checkpoint(exported, device=reload_device)
        reload_evidence = {
            "performed": True,
            "device": reload_device,
            "model_class": type(model).__name__,
            "tokenizer_class": type(tokenizer).__name__,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        }
        del model, tokenizer
        gc.collect()
    return {
        "schema": "alphahebe.model-update-verification.v1",
        "status": "passed" if full_reload else "diagnostic",
        "algorithm": summary["algorithm"],
        "run_id": summary.get("run_id"),
        "decision": summary.get("decision"),
        "baseline_checkpoint": str(baseline.resolve()),
        "candidate_export_kind": export_key,
        "candidate_export": str(export_directory),
        "candidate_checkpoint": str(candidate),
        "export_manifest_verified": True,
        "comparison": comparison,
        "full_reload": reload_evidence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reload-device", default="cpu")
    parser.add_argument("--skip-full-reload", action="store_true")
    args = parser.parse_args()
    try:
        evidence = verify(
            args.baseline.resolve(),
            args.run.resolve(),
            full_reload=not args.skip_full_reload,
            reload_device=args.reload_device,
        )
    except Exception as exc:
        write_json(
            args.output.resolve(),
            {
                "schema": "alphahebe.model-update-verification.v1",
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise
    write_json(args.output.resolve(), evidence)
    print(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
