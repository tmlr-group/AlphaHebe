"""Prepare a native Circle Packing catalog from an existing clean SkyDiscover checkout.

No download, model call, candidate execution or verifier edit occurs here. The
catalog references the caller's unchanged checkout with relative asset paths.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import tempfile
from pathlib import Path

import yaml

_TASK = "circle_packing_square"
_TASK_PATH = Path("benchmarks/math/circle_packing")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_tree(task_root: Path, repository: Path) -> None:
    """Reject unexpected links or large asset trees before reading their bytes."""
    if task_root.is_symlink():
        raise ValueError("Circle Packing preparation does not accept symlink assets")
    if not task_root.is_dir() or not task_root.resolve().is_relative_to(repository):
        raise ValueError(f"Missing original Circle Packing directory: {_TASK_PATH}")
    entries, total = 0, 0
    for path in task_root.rglob("*"):
        entries += 1
        if entries > 1024:
            raise ValueError("Circle Packing assets exceed preparation bounds")
        if path.is_symlink():
            raise ValueError("Circle Packing preparation does not accept symlink assets")
        if path.is_file():
            size = path.stat().st_size
            total += size
            if size > 8 * 1024**2 or total > 64 * 1024**2:
                raise ValueError("Circle Packing assets exceed preparation bounds")


def _functions(path: Path) -> set[str]:
    return {
        node.name
        for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body
        if isinstance(node, ast.FunctionDef)
    }


def prepare_catalog(repository: Path, revision: str, task: str, output: Path) -> dict:
    """Validate original assets, then exclusively create one portable catalog."""
    from packaging.requirements import Requirement

    from alphahebe.integrations.diana.benchmarks.evox_native import validate_native_task
    from alphahebe.integrations.diana.benchmarks.evox_problems import _tree_digest, _verify_checkout

    if task != _TASK:
        raise ValueError(f"This preparation entrypoint supports only {_TASK}")
    repository = repository.expanduser().resolve(strict=True)
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing catalog: {output}")
    if output.is_relative_to(repository):
        raise ValueError("Catalog output must be outside the original SkyDiscover checkout")
    repository, revision = _verify_checkout(repository, revision)
    task_root = repository / _TASK_PATH
    _check_tree(task_root, repository)
    seed = task_root / "initial_program.py"
    evaluator = task_root / "evaluator.py"
    configuration = task_root / "config.yaml"
    if not {"run_packing"} <= _functions(seed) or not {
        "evaluate",
        "run_with_timeout",
        "validate_packing",
    } <= _functions(evaluator):
        raise ValueError("Original Circle Packing seed/verifier interfaces are unsupported")
    settings = yaml.safe_load(configuration.read_text(encoding="utf-8"))
    prompt_settings = settings.get("prompt") if isinstance(settings, dict) else None
    prompt = prompt_settings.get("system_message") if isinstance(prompt_settings, dict) else None
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Original config.yaml requires prompt.system_message")
    requirements = set()
    for path in (task_root / "requirements.txt", task_root / "evaluator/requirements.txt"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                declared = line.strip()
                if declared and not declared.startswith("#"):
                    requirement = Requirement(declared)
                    if requirement.url or requirement.extras or requirement.marker:
                        raise ValueError("Only plain package/version requirements are supported")
                    requirements.add(str(requirement))
    if not requirements:
        raise ValueError("Original Circle Packing dependency declarations are missing")
    native_task = {
        "id": task,
        "source_repository": str(repository),
        "source_revision": revision,
        "seed_file": str(seed),
        "seed_sha256": _sha(seed),
        "public_prompt": prompt,
        "public_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "evaluator_file": str(evaluator),
        "evaluator_sha256": _sha(evaluator),
        "evaluator_tree": str(task_root),
        "evaluator_tree_sha256": _tree_digest(task_root),
        "official_config": str(configuration),
        "official_config_sha256": _sha(configuration),
        "dependency_requirements": sorted(requirements),
        "interface": "run_packing() -> (centers, radii, sum_radii)",
        "helper_files": {},
        "helper_sha256": {},
        "evaluator_env": {},
        "data_files": {},
    }
    for authority in ("search", "promotion"):
        validate_native_task(native_task, authority)
    # Only declared execution paths are relativized; prompt bytes are unchanged.
    for key in (
        "source_repository",
        "seed_file",
        "evaluator_file",
        "evaluator_tree",
        "official_config",
    ):
        native_task[key] = Path(os.path.relpath(native_task[key], output.parent)).as_posix()
    catalog = {"schema_version": 1, "tasks": [native_task]}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=".catalog-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(
                catalog, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Same-directory hard-link publication is atomic and cannot overwrite.
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return catalog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", required=True, type=Path, help="Existing clean SkyDiscover Git checkout"
    )
    parser.add_argument(
        "--revision", required=True, help="Exact lowercase 40-character checkout commit"
    )
    parser.add_argument("--task", required=True, choices=[_TASK])
    parser.add_argument(
        "--output", required=True, type=Path, help="New catalog JSON outside that checkout"
    )
    args = parser.parse_args(argv)
    # Git status must not opportunistically refresh the caller's source index.
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        prepare_catalog(args.repository, args.revision, args.task, args.output)
    except ModuleNotFoundError as exc:
        parser.exit(
            1,
            f"Preparation dependency missing ({exc.name}). Install the pinned AlphaDiana "
            "checkout and AlphaHebe's [diana,evox-native] extras; see README.md#install.\n",
        )
    except (OSError, ValueError, SyntaxError) as exc:
        parser.exit(1, f"Catalog preparation failed: {exc}\n")
    print(f"Prepared {args.task}: {args.output.expanduser().absolute()}")


if __name__ == "__main__":
    main()
