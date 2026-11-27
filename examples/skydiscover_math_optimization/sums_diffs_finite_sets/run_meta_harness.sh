#!/usr/bin/env bash
# Uses a caller-owned alphahebe.baseline-unified.v1 configuration.
# Deployment, artifacts, models, budgets and scoring stay in that configuration.
# This launcher does not reproduce retired matched #142/#151 protocols.
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: SKYDISCOVER_ROOT=/absolute/pinned/checkout PYTHON=/absolute/env/bin/python \
  bash examples/skydiscover_math_optimization/sums_diffs_finite_sets/run_meta_harness.sh [validate|run] \
  --config /absolute/unified.yaml --output /absolute/fresh-output [--resume] [--set PATH=VALUE]

Method: meta_harness. Task: sums_diffs_finite_sets.
The configuration must use alphahebe.baseline-unified.v1 and measurement.benchmark.
Start with validate. No matched-run checkpoints are imported or migrated.
See docs/guides/quickstart.md for the configuration contract.
HELP
  exit 0
fi
command=run
if [[ "${1:-}" == "validate" || "${1:-}" == "run" ]]; then
  command="$1"
  shift
fi
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
: "${SKYDISCOVER_ROOT:?Set SKYDISCOVER_ROOT to the clean pinned upstream checkout}"
exec "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "$command" "$@" \
  --skydiscover-root "$SKYDISCOVER_ROOT" --skydiscover-task "math/sums_diffs_finite_sets" \
  --set "method=meta_harness"
