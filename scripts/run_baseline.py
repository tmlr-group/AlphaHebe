#!/usr/bin/env python3
"""Single public entry point for configuration-driven baseline experiments.

Examples::

    python scripts/run_baseline.py validate \\
        --config /absolute/unified.yaml --output out
    python scripts/run_baseline.py run \\
        --config /absolute/unified.yaml --output out
    python scripts/run_baseline.py report --output out

Validation writes only the requested/resolved plan and capability ledgers. It
never starts a model, container, evaluator, trainer, or optimizer.
"""

from __future__ import annotations

import argparse
import copy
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

from alphahebe.workflows.baselines.config import merge_cli, parse_yaml, read_yaml  # noqa: E402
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
    """Load the adjacent asset catalog only for SkyDiscover-specific CLI flags."""
    from importlib.util import module_from_spec, spec_from_file_location

    path = Path(__file__).resolve().with_name("skydiscover_catalog.py")
    if not path.is_file():
        raise UnifiedSpecificationError("SkyDiscover flags require the baseline CLI catalog script")
    spec = spec_from_file_location("hebe_skydiscover_catalog", path)
    if spec is None or spec.loader is None:
        raise UnifiedSpecificationError(f"Cannot load SkyDiscover catalog {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(path: Path) -> dict[str, Any]:
    return parse_yaml(sys.stdin.read()) if str(path) == "-" else read_yaml(path)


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
    input_path = Path(args.config)
    config_path = Path.cwd() / "stdin.yaml" if str(input_path) == "-" else input_path.resolve()
    raw = _load(input_path)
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
                if not measurement.get("search_only") or "promotion" in measurement:
                    raise UnifiedSpecificationError(
                        "--skydiscover-task requires a benchmark recipe or search-only envelope"
                    )
                envelope = measurement.get("search")
                if not isinstance(envelope, dict) or not isinstance(
                    envelope.get("configuration"), dict
                ):
                    raise UnifiedSpecificationError("Search-only requires a configuration mapping")
                configuration = envelope["configuration"]
                if (
                    configuration.get("benchmark_name") != benchmark["name"]
                    or configuration.get("scorer_name") != benchmark["name"]
                ):
                    raise UnifiedSpecificationError(
                        "SkyDiscover task assets must match the search benchmark and scorer"
                    )
                settings = configuration.setdefault("benchmark_config", {})
                if not isinstance(settings, dict):
                    raise UnifiedSpecificationError("Search benchmark_config must be a mapping")
                for key, value in benchmark["config"].items():
                    if key in settings and settings[key] != value:
                        raise UnifiedSpecificationError(
                            f"SkyDiscover task assets conflict with search benchmark_config.{key}"
                        )
                    settings[key] = value
            else:
                existing = measurement.get("benchmark")
                if existing is not None and not isinstance(existing, dict):
                    raise UnifiedSpecificationError(
                        "measurement.benchmark must be a mapping before task injection"
                    )
                merged = dict(benchmark)
                if existing:
                    for key, value in existing.items():
                        if key not in {"name", "config"}:
                            merged[key] = copy.deepcopy(value)
                measurement["benchmark"] = merged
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
        command.add_argument("--recovery-binding", type=Path)
        command.add_argument("--recover", action="store_true")
        command.add_argument("--solution-rounds", type=int)
        command.add_argument("--apollo-python", type=Path)
        command.add_argument("--apollo-package-sha256")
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
        if args.recover:
            if not args.resume or args.recovery_binding is not None:
                raise UnifiedSpecificationError("--recover requires --resume without a binding")
            from alphahebe.integrations.diana.optimization.automatic_recovery import (
                run_recovery,
            )

            print(
                "Recovering the frozen execution plan; current recipe overrides are not applied",
                file=sys.stderr,
            )
            print(
                json.dumps(
                    run_recovery(args.output, preflight=args.command == "validate"),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        plan = _compile(args)
        receipts = None
        if args.skydiscover_task is not None:
            if plan.legacy is not None:
                benchmark = plan.legacy["benchmark"]
            elif "benchmark" in plan.measurement:
                benchmark = plan.measurement["benchmark"]
            else:
                configuration = plan.measurement["search"]["configuration"]
                benchmark = {
                    "name": configuration["benchmark_name"],
                    "config": configuration["benchmark_config"],
                    "scorer_config": configuration.get("scorer_config", {}),
                }
            receipts = _task_catalog().preflight_scorer(benchmark)
        if args.solution_rounds is not None:
            from alphahebe.integrations.diana.optimization.solution import (
                prepare_solution,
                run_solution,
            )

            if args.resume:
                raise UnifiedSpecificationError(
                    "Fixed solution runs require a fresh output; resume is unsupported"
                )
            spec, settings, tools = prepare_solution(
                plan,
                rounds=args.solution_rounds,
                apollo_python=args.apollo_python,
                apollo_digest=args.apollo_package_sha256,
            )
            if args.command == "validate":
                write_plan(plan, args.output)
                from alphahebe._internal.json_file import write_json

                write_json(args.output / "execution-plan.json", settings)
                if receipts is not None:
                    write_json(args.output / "scorer-preflight.json", receipts)
                print(
                    json.dumps(
                        {"status": "validated", "route": "fixed_solution", "plan": plan.identity}
                    )
                )
            else:
                result = run_solution(
                    plan, spec, settings, tools, args.output, scorer_preflight=receipts
                )
                print(json.dumps(result, indent=2))
            return 0
        if args.apollo_python is not None or args.apollo_package_sha256 is not None:
            raise UnifiedSpecificationError("Apollo flags apply only to --solution-rounds")
        if args.recovery_binding is not None and args.command != "run":
            raise UnifiedSpecificationError("Recovery binding is only accepted for run")
        if args.command == "validate":
            route, execution = prepare_plan(plan, args.output)
            path = write_plan(plan, args.output)
            from alphahebe._internal.json_file import write_json

            write_json(args.output / "execution-plan.json", effective_plan(route, execution))
            if receipts is not None:
                write_json(args.output / "scorer-preflight.json", receipts)
            print(json.dumps({"status": "validated", "plan": str(path), "digest": plan.identity}))
            return 0
        binding = json.loads(args.recovery_binding.read_text()) if args.recovery_binding else None
        result = run_plan(
            plan,
            args.output,
            resume=args.resume,
            recovery_binding=binding,
            scorer_preflight=receipts,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (ValueError, TypeError) as exc:
        print(f"baseline configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
