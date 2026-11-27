#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec "${PYTHON:-python}" -I "$repo_root/examples/skydiscover_math_optimization/sky_discover_matrix.py" run \
  --task third_autocorr_ineq --method meta_harness "$@"
