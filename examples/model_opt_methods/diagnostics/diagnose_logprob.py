"""Capture/replay FP32 vLLM logprobs and independently score the same tokens in HF.

Each phase writes a new JSON file; failures never overwrite earlier evidence.
Inputs are explicit token arrays. This diagnostic does not run a GRPO update.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def read_cases(path):
    document = json.loads(Path(path).read_text())
    cases = document["cases"]
    names = set()
    for case in cases:
        name = case["name"]
        if not isinstance(name, str) or not name:
            raise ValueError("Case names must be nonempty strings")
        if name in names:
            raise ValueError(f"Duplicate case: {name}")
        names.add(name)
        for field in ("prompt_ids", "response_ids"):
            ids = case.get(field)
            if field == "response_ids" and field not in case:
                continue
            if not ids or any(type(token) is not int or token < 0 for token in ids):
                raise ValueError(f"Invalid {field} in {name}")
        if "response_mask" in case and case["response_mask"] != [1] * len(
            case.get("response_ids", [])
        ):
            raise ValueError("This unpadded diagnostic requires an all-one response mask")
    if not cases:
        raise ValueError("At least one case is required")
    return document


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def trace_identity(args, case):
    manifest = json.loads(Path(args.model_manifest).read_text())
    return {
        "tokens_sha256": digest([case["prompt_ids"], case["response_ids"]]),
        "model": str(Path(args.model).resolve()),
        "config_sha256": hashlib.sha256(
            (Path(args.model) / "config.json").read_bytes()
        ).hexdigest(),
        "model_content_sha256": digest(
            [(entry["name"], entry["bytes"], entry["sha256"]) for entry in manifest["files"]]
        ),
    }


def comparison(reference, observed):
    if not reference or len(reference) != len(observed):
        raise ValueError("Logprob arrays must have equal, nonzero length")
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in reference + observed
    ):
        raise ValueError("Logprobs must be finite, nonpositive numbers")
    signed = [b - a for a, b in zip(reference, observed, strict=True)]
    if max(signed) > math.log(sys.float_info.max):
        raise ValueError("Logprob difference exceeds the finite ratio range")
    ordered = sorted(abs(x) for x in signed)
    ratios = [math.exp(x) for x in signed]
    return {
        "n": len(ordered),
        "mean_abs": statistics.fmean(ordered),
        "p50_abs": statistics.median(ordered),
        "p90_abs": ordered[math.ceil(0.9 * len(ordered)) - 1],
        "p99_abs": ordered[math.ceil(0.99 * len(ordered)) - 1],
        "max_abs": ordered[-1],
        "count_abs_over_0.05": sum(x > 0.05 for x in ordered),
        "ratio_min": min(ratios),
        "ratio_max": max(ratios),
        # A distribution diagnostic, NOT the fraction clipped by an actor loss.
        "count_ratio_outside_0.8_1.2": sum(x < 0.8 or x > 1.2 for x in ratios),
        "signed_observed_minus_reference": signed,
    }


def provenance(args, document):
    model = Path(args.model).resolve()
    config_digest = hashlib.sha256((model / "config.json").read_bytes()).hexdigest()
    previous = document.get("metadata")
    if previous and (previous["model"] != str(model) or previous["config_sha256"] != config_digest):
        raise ValueError("Replay model/config differs from the capture")
    manifest_digest = None
    if args.model_manifest:
        manifest_bytes = Path(args.model_manifest).read_bytes()
        manifest = json.loads(manifest_bytes)
        if Path(manifest["model"]).resolve() != model:
            raise ValueError("Model manifest belongs to a different checkpoint")
        for entry in manifest["files"]:
            path = (model / entry["name"]).resolve()
            # Hub snapshots use symlinks to sibling blobs, so compare metadata
            # with the precomputed manifest rather than require snapshot containment.
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"]):
                raise ValueError(f"Checkpoint changed since hashing: {entry['name']}")
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    return {
        "schema": "alphahebe.logprob-diagnostic.v1",
        "phase": args.phase,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "vllm", "numpy", "accelerate")
        },
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "diagnostic_source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.glob("*logprob*.py")
        },
        "model": str(model),
        "config_sha256": config_digest,
        "model_manifest_sha256": manifest_digest,
        "tokenizer_files_sha256": {
            name: hashlib.sha256((model / name).read_bytes()).hexdigest()
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "special_tokens_map.json",
                "merges.txt",
                "vocab.json",
            )
            if (model / name).is_file()
        },
        "sequence_layout": {
            "batch_size": 1,
            "padding": False,
            "token_order": "prompt_ids + response_ids",
            "positions": "0 .. len(prompt_ids + response_ids)-1",
            "attention_mask": "all tokens valid, causal",
            "response_mask": "all response tokens trainable; no prompt tokens trainable",
            "prediction_positions": "len(prompt_ids)-1 .. len(prompt_ids + response_ids)-2",
        },
        "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        "case_tokens_sha256": digest(
            [(c["prompt_ids"], c.get("response_ids")) for c in document["cases"]]
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "arguments": vars(args),
    }


def vllm_cases(args, document):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    cases = document["cases"]
    required_length = max(
        len(c["prompt_ids"])
        + len(c.get("response_ids", []))
        + (0 if c.get("response_ids") else args.max_new_tokens)
        + 1
        for c in cases
    )
    max_length = args.max_model_len or document.get("engine_kwargs", {}).get(
        "max_model_len", required_length
    )
    if max_length < required_length:
        raise ValueError("Configured model length cannot hold the frozen cases")
    engine_kwargs = dict(
        model=args.model,
        dtype="float32",
        tensor_parallel_size=args.tp,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=args.prefill_chunk,
        max_model_len=max_length,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        attention_backend=args.attention_backend,
        worker_cls=(
            "examples.model_opt_methods.diagnostics._logprob_trace_worker.TraceWorker"
            if args.trace_directory
            else "alphahebe.integrations.diana.serving.fp32_gdn.FP32GDNWorker"
        ),
        block_size=512,
        limit_mm_per_prompt={"image": 0, "video": 0},
        additional_config={"gdn_prefill_backend": "triton"},
        generation_config="vllm",
        logprobs_mode="processed_logprobs",
        seed=1234,
    )
    llm = LLM(**engine_kwargs)
    results = []
    for case_index, case in enumerate(cases):
        result = dict(case)
        if "response_ids" not in case:
            sampling = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seed=1234,
                max_tokens=args.max_new_tokens,
                logprobs=0,
            )
            output = llm.generate([TokensPrompt(prompt_token_ids=case["prompt_ids"])], sampling)[
                0
            ].outputs[0]
            result["response_ids"] = list(output.token_ids)
            result["rollout_logprobs"] = [
                step[token].logprob
                for step, token in zip(output.logprobs, output.token_ids, strict=True)
            ]
            result["finish_reason"] = output.finish_reason
            result["rollout_attention_backend"] = args.attention_backend
        full = result["prompt_ids"] + result["response_ids"]
        scoring = SamplingParams(
            temperature=1.0, top_p=1.0, top_k=-1, max_tokens=1, prompt_logprobs=0, seed=1234
        )
        if args.trace_directory:
            print(
                "trace layers",
                llm.collective_rpc(
                    "start_hebe_trace",
                    args=(
                        f"{args.trace_directory}/case-{case_index}",
                        trace_identity(args, result),
                    ),
                ),
                flush=True,
            )
        scored = llm.generate([TokensPrompt(prompt_token_ids=full)], scoring)[0]
        if args.trace_directory:
            print("trace calls", llm.collective_rpc("stop_hebe_trace"), flush=True)
        result["prefill_logprobs"] = [
            scored.prompt_logprobs[len(result["prompt_ids"]) + i][token].logprob
            for i, token in enumerate(result["response_ids"])
        ]
        result["prefill_attention_backend"] = args.attention_backend
        results.append(result)
        print("completed", case["name"], len(result["response_ids"]), flush=True)
    return {"engine_kwargs": engine_kwargs, "cases": results}


def hf_cases(args, document):
    import torch
    from transformers import AutoModelForImageTextToText

    for case in document["cases"]:
        if not case.get("response_ids"):
            raise ValueError("HF scoring requires frozen response_ids")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.float32,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={
            **{i: args.hf_gpu_memory for i in range(torch.cuda.device_count())},
            "cpu": "400GiB",
        },
    ).eval()
    device = model.get_input_embeddings().weight.device
    results = []
    with torch.inference_mode():
        for case_index, case in enumerate(document["cases"]):
            count = len(case["response_ids"])
            ids = torch.tensor([case["prompt_ids"] + case["response_ids"]], device=device)
            route_handles = []
            if args.hf_routes_from:
                from examples.model_opt_methods.diagnostics._logprob_trace import replay_hf_routes

                route_handles = replay_hf_routes(
                    model, f"{args.hf_routes_from}/case-{case_index}", trace_identity(args, case)
                )
            trace = None
            if args.trace_directory:
                from examples.model_opt_methods.diagnostics._logprob_trace import start_hf_trace

                trace = start_hf_trace(
                    model,
                    f"{args.trace_directory}/case-{case_index}",
                    torch.arange(ids.shape[1]),
                    trace_identity(args, case),
                )
            # Retain only response predictions, avoiding a context x vocabulary allocation.
            logits = model(ids, use_cache=False, logits_to_keep=count + 1).logits[0, :-1]
            if trace is not None:
                trace.close()
            for handle in route_handles:
                handle.remove()
            if len(logits) != count:
                raise ValueError("HF response/logit alignment failed")
            targets = torch.tensor(case["response_ids"], device=logits.device)
            values = logits.gather(1, targets[:, None]).squeeze(1) - logits.logsumexp(-1)
            result = dict(case, hf_logprobs=values.double().cpu().tolist())
            result["comparisons"] = {}
            for field in ("rollout_logprobs", "prefill_logprobs"):
                if field in case:
                    result["comparisons"][field + "_to_hf"] = comparison(
                        case[field], result["hf_logprobs"]
                    )
            if "rollout_logprobs" in case and "prefill_logprobs" in case:
                result["comparisons"]["rollout_to_prefill"] = comparison(
                    case["rollout_logprobs"], case["prefill_logprobs"]
                )
            results.append(result)
            print(
                case["name"],
                json.dumps(
                    {
                        k: {
                            field: value
                            for field, value in stats.items()
                            if field != "signed_observed_minus_reference"
                        }
                        for k, stats in result["comparisons"].items()
                    }
                ),
                flush=True,
            )
            del logits, values
    return {"device_map": model.hf_device_map, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("vllm", "hf"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", help="Precomputed full file SHA256/size/mtime manifest")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--hf-gpu-memory", default="72GiB")
    parser.add_argument("--trace-directory")
    parser.add_argument("--hf-routes-from", help="Counterfactual diagnostic, not a parity repair")
    parser.add_argument(
        "--attention-backend", choices=("FLEX_ATTENTION", "TRITON_ATTN"), default="FLEX_ATTENTION"
    )
    args = parser.parse_args()
    if args.hf_routes_from and args.phase != "hf":
        parser.error("--hf-routes-from is an HF-only counterfactual")
    if (args.trace_directory or args.hf_routes_from) and not args.model_manifest:
        parser.error("Layer capture/replay requires --model-manifest for checkpoint identity")
    if args.tp < 1 or args.max_new_tokens < 1 or args.prefill_chunk < 1:
        parser.error("TP, response limit, and prefill chunk must be positive")
    for package, expected in (("torch", "2.10.0"), ("vllm", "0.19.1"), ("transformers", "5.12.1")):
        if importlib.metadata.version(package).split("+")[0] != expected:
            raise ValueError(f"This diagnostic requires {package}=={expected}")
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    document = read_cases(args.input)
    metadata = provenance(args, document)
    start = time.monotonic()
    data = vllm_cases(args, document) if args.phase == "vllm" else hf_cases(args, document)
    output = {"metadata": metadata, "elapsed_seconds": time.monotonic() - start, **data}
    with Path(args.output).open("x") as stream:
        json.dump(output, stream, indent=2)


if __name__ == "__main__":
    main()
