#!/usr/bin/env python3
"""Compatibility wrapper for the issue #38 Meta-Harness matrix scheduler.

New configurations should use ``run_baseline.py``.  This wrapper keeps the
published matrix commands working and, when ``--config`` is supplied, routes
through the same unified compiler/runner rather than creating a second config
authority.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphahebe.experiments.dispatch import run_plan  # noqa: E402
from alphahebe.experiments.meta_matrix import (  # noqa: E402
    build_plan,
    execute_plan,
    report_matrix,
    save_plan,
)
from alphahebe.experiments.unified import (  # noqa: E402
    CapabilityBlocked,
    UnifiedSpecificationError,
    compile_config,
    write_plan,
)


def _load_unified(path: Path, overrides: list[str]) -> Any:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise UnifiedSpecificationError(f"cannot read configuration {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise UnifiedSpecificationError("configuration must be a YAML mapping")
    parsed: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise UnifiedSpecificationError(f"--set requires PATH=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        parsed[key] = yaml.safe_load(value)
    return compile_config(raw, base_dir=path.parent, overrides=parsed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "report"))
    parser.add_argument("--config-root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", dest="set_values", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="smoke")
    parser.add_argument("--benchmark", choices=("ale", "evox", "all"), default="evox")
    parser.add_argument("--skydiscover", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--api-base")
    parser.add_argument("--proposer-api-base")
    parser.add_argument("--runtime-record", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--ale-seed-definition", type=Path)
    parser.add_argument("--non-thinking-smoke", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.config is not None:
            plan = _load_unified(args.config.resolve(), args.set_values)
            if args.command == "plan":
                path = write_plan(plan, args.output)
                print(json.dumps({"status": "validated", "plan": str(path)}))
                return 0
            if args.command == "run":
                print(json.dumps(run_plan(plan, args.output), indent=2, sort_keys=True))
                return 0
            report_path = args.output.resolve() / "experiment.json"
            if not report_path.is_file():
                raise UnifiedSpecificationError(f"missing report: {report_path}")
            print(report_path.read_text())
            return 0
        if args.command == "plan":
            plan = build_plan(
                args.config_root,
                mode=args.mode,
                benchmark=args.benchmark,
                skydiscover=args.skydiscover,
                image=args.image,
                api_base=args.api_base,
                proposer_api_base=args.proposer_api_base,
                runtime_record=args.runtime_record,
                non_thinking_smoke=args.non_thinking_smoke,
            )
            save_plan(plan, args.output)
            print(json.dumps({"status": "planned", "output": str(args.output.resolve())}))
            return 0
        if args.command == "run":
            execute_plan(
                args.output,
                approval=args.approval,
                ale_seed_definition=args.ale_seed_definition,
            )
            print(json.dumps({"status": "completed", "output": str(args.output.resolve())}))
            return 0
        print(json.dumps(report_matrix(args.output), indent=2, sort_keys=True))
        return 0
    except (UnifiedSpecificationError, CapabilityBlocked) as exc:
        print(f"baseline configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
