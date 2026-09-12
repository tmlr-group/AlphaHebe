"""Attest the optional trainer's actual import origins and pinned clean sources."""

import importlib.util
import json
import subprocess
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

from alphahebe.integrations.diana.provenance import implementation_identity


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
