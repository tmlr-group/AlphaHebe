#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON:-python}" -I -c 'import runpy,sys; root=sys.argv.pop(1); sys.path.append(root); runpy.run_module("examples.integer_reasoning.experiment",run_name="__main__")' "$repo_root" compare "$@"
