#!/usr/bin/env python3
"""Single public entry point for configuration-driven baseline experiments.

Examples::

    python scripts/run_baseline.py validate \\
        --config examples/method_templates/meta_harness.yaml --output out
    python scripts/run_baseline.py run \\
        --config examples/method_templates/meta_harness.yaml --output out
    python scripts/run_baseline.py report --output out

Validation writes only the requested/resolved plan and capability ledgers. It
never starts a model, container, evaluator, trainer, or optimizer.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml

if find_spec("alphahebe") is None:
    # Preserve direct invocation from a source checkout without shadowing an
    # independent installed candidate.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphahebe.workflows.baselines.config import merge_cli, read_yaml  # noqa: E402
from alphahebe.workflows.baselines.dispatch import (  # noqa: E402
    effective_plan,
    prepare_plan,
    run_plan,
)
from alphahebe.workflows.baselines.unified import (
    UnifiedSpecificationError,
    compile_config,
    write_plan,
)


def _task_catalog():
    """Load the optional source recipe only for SkyDiscover-specific CLI flags."""
    from importlib.util import module_from_spec, spec_from_file_location

    path = (
        Path(__file__).resolve().parents[1]
        / "examples/text_opt_methods/harness_optimization/skydiscover/tasks.py"
    )
    if not path.is_file():
        raise UnifiedSpecificationError("SkyDiscover flags require the repository source examples")
    spec = spec_from_file_location("hebe_skydiscover_catalog", path)
    if spec is None or spec.loader is None:
        raise UnifiedSpecificationError(f"Cannot load SkyDiscover catalog {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(path: Path) -> dict[str, Any]:
    return read_yaml(path)


def _overrides(values: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in values:
        if "=" not in item:
            raise UnifiedSpecificationError(f"--set requires PATH=VALUE, got {item!r}")
        path, raw = item.split("=", 1)
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise UnifiedSpecificationError(f"invalid --set value {item!r}: {exc}") from exc
        result[path] = value
    return result


def _compile(args: argparse.Namespace):
    config_path = Path(args.config).resolve()
    raw = _load(config_path)
    if "algorithm" in raw:
        raw = merge_cli(
            raw, {key: getattr(args, key) for key in ("harness", "model", "algorithm", "benchmark")}
        )
    elif any(
        getattr(args, key) is not None for key in ("harness", "model", "algorithm", "benchmark")
    ):
        raise UnifiedSpecificationError("use --set for unified configuration overrides")
    if args.skydiscover_task is not None:
        if args.skydiscover_root is None:
            raise UnifiedSpecificationError("--skydiscover-task requires --skydiscover-root")
        benchmark = _task_catalog().benchmark_for_task(args.skydiscover_root, args.skydiscover_task)
        if "algorithm" in raw:
            if args.benchmark is not None:
                raise UnifiedSpecificationError("--skydiscover-task replaces --benchmark")
            raw["benchmark"] = benchmark
        else:
            measurement = dict(raw.get("measurement") or {})
            if "search" in measurement or "promotion" in measurement:
                raise UnifiedSpecificationError(
                    "--skydiscover-task requires a benchmark-based recipe"
                )
            measurement["benchmark"] = benchmark
            raw["measurement"] = measurement
    elif args.skydiscover_root is not None:
        raise UnifiedSpecificationError("--skydiscover-root requires --skydiscover-task")
    return compile_config(raw, base_dir=config_path.parent, overrides=_overrides(args.set_values))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--set", dest="set_values", action="append", default=[])
        command.add_argument("--resume", action="store_true")
        command.add_argument("--skydiscover-root", type=Path)
        command.add_argument("--skydiscover-task")
        for key in ("harness", "model", "algorithm", "benchmark"):
            command.add_argument("--" + key)
    inventory = sub.add_parser("list-skydiscover")
    inventory.add_argument("--skydiscover-root", required=True, type=Path)
    report = sub.add_parser("report")
    report.add_argument("--output", required=True, type=Path)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("--") and argv[0] not in {"--help", "-h"}:
        argv.insert(0, "run")
    args = parser.parse_args(argv)
    try:
        if args.command == "list-skydiscover":
            print(
                json.dumps(
                    _task_catalog().static_tasks(args.skydiscover_root), indent=2, sort_keys=True
                )
            )
            return 0
        if args.command == "report":
            report_path = args.output.resolve() / "experiment.json"
            if not report_path.is_file():
                raise UnifiedSpecificationError(f"missing report: {report_path}")
            print(json.dumps(json.loads(report_path.read_text()), indent=2, sort_keys=True))
            return 0
        plan = _compile(args)
        if args.command == "validate":
            route, execution = prepare_plan(plan, args.output)
            path = write_plan(plan, args.output)
            from alphahebe._internal.json_file import write_json

            write_json(args.output / "execution-plan.json", effective_plan(route, execution))
            print(json.dumps({"status": "validated", "plan": str(path), "digest": plan.identity}))
            return 0
        result = run_plan(plan, args.output, resume=args.resume)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (ValueError, TypeError) as exc:
        print(f"baseline configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
