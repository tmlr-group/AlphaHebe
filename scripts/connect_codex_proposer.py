#!/usr/bin/env python3
"""Command entry point for alphahebe.integrations.providers.codex_tunnel_cli."""

import sys
from importlib.util import find_spec
from pathlib import Path

if find_spec("alphahebe") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphahebe.integrations.providers.codex_tunnel_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
