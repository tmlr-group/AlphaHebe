#!/usr/bin/env python3
"""Supervise an existing experiment through its task Bash and run_baseline.py."""

from __future__ import annotations

import argparse
import json
import sys
from importlib.util import find_spec
from pathlib import Path

if find_spec("alphahebe") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphahebe.workflows.baselines.recovery_supervisor import supervise  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    return supervise(json.loads(args.config.read_text()))


if __name__ == "__main__":
    raise SystemExit(main())
