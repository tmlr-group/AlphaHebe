"""Attest the optional trainer's actual import origins and pinned clean sources."""

import importlib.util
import json
import subprocess
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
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
            peft = import_module("peft")
            peft.LoraConfig(
                task_type="CAUSAL_LM",
                r=1,
                lora_alpha=1,
                target_modules="all-linear",
                target_parameters=None,
                exclude_modules=None,
                bias="none",
            )
            if algorithm == "grpo":
                _check_layered_lora_state(peft)
    except Exception as error:
        raise RuntimeError(
            f"{algorithm} training dependency preflight failed before sampling; "
            "use compatible Torch, FlashAttention, PEFT and pinned trainer dependencies "
            "(see the chained import error)"
        ) from error


def _check_layered_lora_state(peft):
    """Exercise verl's relative layer-state extraction without loading weights."""
    import torch

    with torch.random.fork_rng(devices=[]):
        model = peft.get_peft_model(
            torch.nn.Sequential(torch.nn.Linear(2, 2, device="cpu")),
            peft.LoraConfig(r=1, lora_alpha=1, target_modules=["0"], bias="none"),
        )
        layer = model.base_model.model[0]
        state = peft.get_peft_model_state_dict(model, state_dict=layer.state_dict())
        expected = {
            "lora_A.weight": layer.lora_A["default"].weight,
            "lora_B.weight": layer.lora_B["default"].weight,
        }
        if set(state) != set(expected) or any(
            not torch.equal(state[name], value) for name, value in expected.items()
        ):
            raise RuntimeError(
                "PEFT does not preserve per-layer LoRA weights required by pinned verl; "
                "choose a compatible PEFT build before GRPO sampling"
            )


def _optional_dependency_versions():
    result = {}
    for name in ("peft", "flash-attn", "vllm"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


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
        "dependencies": _optional_dependency_versions()
        | {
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
