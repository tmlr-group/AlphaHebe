"""Select static SkyDiscover tasks for the existing Diana evaluator route."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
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


def preflight_scorer(benchmark: dict) -> list[dict[str, str]]:
    """Inspect Diana's resolved evaluator without starting scoring or model work."""
    if benchmark.get("name") != "evox_problems":
        raise SpecificationError(
            "SkyDiscover launchers require evox_problems; use a separate evox_native configuration"
        )
    from alphadiana.benchmarks.skydiscover.problems import (
        EvoXProblemsBenchmark,
        EvoXProblemsScorer,
    )

    scorer = EvoXProblemsScorer()
    scorer.setup(benchmark.get("scorer_config", {}))
    receipts = []
    try:
        tasks = EvoXProblemsBenchmark().load_tasks(benchmark["config"])
        for task in tasks:
            scorer.validate_task(task)
            evaluator = Path(task.metadata["repository_path"]) / task.metadata["evaluator"]
            backend = "podman" if evaluator.is_dir() else "python"
            receipt = {"task": task.task_id, "backend": backend, "evaluator": str(evaluator)}
            print(json.dumps({"scorer_preflight": receipt}), file=sys.stderr)
            if backend == "podman":
                executable = shutil.which("podman")
                if executable is None:
                    raise SpecificationError(
                        f"Scorer {task.task_id} selects Podman ({evaluator}). Install Podman "
                        "and start its machine/service before validate or run. On macOS, use "
                        "'podman machine init' (once), 'podman machine start', then 'podman info'. "
                        "For native Circle Packing, use the separate evox_native recipe in "
                        "docs/guides/skydiscover-scoring.md; the container recipe is unchanged."
                    )
                try:
                    result = subprocess.run(
                        [executable, "info", "--format", "json"],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired) as error:
                    raise SpecificationError(
                        "Podman scorer prerequisite probe failed; check 'podman info' "
                        "and start the selected machine/service"
                    ) from error
                if result.returncode:
                    raise SpecificationError(
                        "Podman scorer is installed but unavailable; check 'podman info' "
                        "and start the selected machine/service. " + result.stderr.strip()[-1000:]
                    )
            receipts.append(receipt)
    finally:
        scorer.teardown()
    return receipts
