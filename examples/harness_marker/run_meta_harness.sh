#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON:-python}" -I -c 'import runpy,sys; root=sys.argv.pop(1); sys.path.append(root); runpy.run_module("examples.harness_marker.run",run_name="__main__")' "$repo_root" --method meta_harness "$@"
