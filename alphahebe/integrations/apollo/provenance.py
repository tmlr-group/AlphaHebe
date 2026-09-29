"""Attest the optional trainer's actual import origins and pinned clean sources."""

import importlib.util
import json
import subprocess
from importlib import import_module
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

from alphahebe.integrations.diana.provenance import implementation_identity


def preflight_training(algorithm: str, *, lora: bool = False) -> None:
    """Check actual trainer imports and CUDA-extension ABI before paid sampling."""
    modules = {
        "sft": "verl.trainer.sft_trainer",
        "grpo": "alphahebe.integrations.apollo.grpo_runner",
    }
    if algorithm not in modules:
        raise ValueError("unsupported training algorithm")
    try:
        # The pinned trainer imports FlashAttention even for text-only batches.
        # Package metadata alone misses a binary built for a different Torch.
        import_module("flash_attn")
        import_module(modules[algorithm])
        if lora:
            # Exercise the pinned trainer's constructor contract without loading
            # weights. Older PEFT imports successfully but rejects these fields.
            import_module("peft").LoraConfig(
                task_type="CAUSAL_LM",
                r=1,
                lora_alpha=1,
                target_modules="all-linear",
                target_parameters=None,
                exclude_modules=None,
                bias="none",
            )
    except Exception as error:
        raise RuntimeError(
            f"{algorithm} training dependency preflight failed before sampling; "
            "use compatible Torch, FlashAttention, PEFT and pinned trainer dependencies "
            "(see the chained import error)"
        ) from error


def verify_runtime() -> dict:
    pins = json.loads(files(__package__).joinpath("pin.json").read_text())
    roots = {}
    for package, key in (("alphaapollo", "apollo"), ("verl", "verl")):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.origin:
            raise RuntimeError(
                f"install the pinned {package} source in the isolated training environment"
            )
        root = Path(spec.origin).resolve().parent.parent
        if not (root / ".git").exists():
            raise RuntimeError(f"{package} must load from its pinned Git checkout")
        command = ["git", "-C", str(root)]
        if subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip() != pins[key]:
            raise RuntimeError(f"{package} import does not match the training pin")
        if subprocess.check_output([*command, "status", "--porcelain", "--untracked-files=all"]):
            raise RuntimeError(f"{package} source must be clean before training")
        roots[package] = root
    if roots["verl"] != roots["alphaapollo"] / "third_party" / "verl":
        raise RuntimeError("training must use Apollo's own pinned verl submodule")
    if Path(__file__).resolve().is_relative_to(roots["alphaapollo"]):
        raise RuntimeError("Apollo's bundled legacy Hebe must not shadow standalone AlphaHebe")
    return {
        "implementation": implementation_identity(),
        "commits": pins,
        "origins": {key: str(value) for key, value in roots.items()},
        "dependencies": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "tokenizers",
                "tensordict",
                "torchdata",
                "hydra-core",
            )
        },
    }
