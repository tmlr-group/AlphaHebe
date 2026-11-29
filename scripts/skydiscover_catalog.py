"""Select static SkyDiscover tasks for the existing Diana evaluator route."""

from __future__ import annotations

import subprocess
from pathlib import Path

from alphahebe.workflows.baselines.config import SpecificationError

# This checkout's evaluator API is the one used by Diana's evox_problems adapter.
REVISION = "700711ec4c37d0be677456f66d38461310c0bcf8"
_FAMILIES = ("math", "ADRS", "qnn_circuit_topology", "prompt_optimization", "gpu_mode")


def _git(repository: Path, *arguments: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repository), *arguments],
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SpecificationError(f"Cannot inspect SkyDiscover checkout {repository}") from exc


def static_tasks(repository: Path) -> dict[str, dict[str, str]]:
    """Resolve tracked single-file tasks from the pinned upstream tree."""
    repository = repository.resolve()
    if _git(repository, "rev-parse", "--show-toplevel") != str(repository):
        raise SpecificationError("Pass the SkyDiscover Git root")
    if _git(repository, "rev-parse", "HEAD") != REVISION:
        raise SpecificationError(f"SkyDiscover must be checked out at {REVISION}")
    if _git(repository, "status", "--porcelain", "--untracked-files=all"):
        raise SpecificationError("SkyDiscover checkout must be clean")
    tracked = _git(repository, "ls-tree", "-r", "--name-only", "HEAD", "benchmarks")
    paths = {Path(path) for path in tracked.splitlines()}

    tasks = {}
    for seed in sorted(paths):
        if seed.name not in {"initial_program.py", "initial_prompt.txt"}:
            continue
        family, *variant = seed.parent.relative_to("benchmarks").parts
        if family not in _FAMILIES:
            continue
        problem = seed.parent
        evaluator = problem / "evaluator"
        has_container = {evaluator / "Dockerfile", evaluator / "evaluate.sh"} <= paths
        if not has_container and problem / "evaluator.py" not in paths:
            continue
        selector = problem.relative_to("benchmarks").as_posix()
        identifier = "_".join(variant) or family
        entry = {"id": identifier, "path": problem.as_posix()}
        if seed.name == "initial_prompt.txt":
            config = problem / "config_evox.yaml"
            if config not in paths:
                raise SpecificationError(f"Missing upstream prompt configuration for {selector}")
            entry.update(
                initial_program=seed.as_posix(),
                config=config.as_posix(),
                language="text",
            )
        if selector in tasks:
            raise SpecificationError(f"Multiple upstream seeds for {selector}")
        tasks[selector] = entry

    if not tasks:
        raise SpecificationError("No supported static task assets in SkyDiscover checkout")
    festival = Path("benchmarks/image_gen/sky_festival")
    if {festival / "config.yaml", festival / "evaluator.py"} <= paths:
        tasks["image_gen/sky_festival"] = {"id": "sky_festival", "path": festival.as_posix()}
    return tasks


def benchmark_for_task(repository: Path, selector: str) -> dict:
    tasks = static_tasks(repository)
    if selector not in tasks:
        raise SpecificationError(f"Unknown static SkyDiscover task {selector!r}; list tasks first")
    return {
        "name": "evox_problems",
        "config": {
            "repository_path": str(repository.resolve()),
            "revision": REVISION,
            "problems": [tasks[selector]],
        },
        "timeout_seconds": 7200,
        "num_samples": 1,
    }
