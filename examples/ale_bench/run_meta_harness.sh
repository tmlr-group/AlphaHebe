#!/usr/bin/env bash
# Uses a caller-owned alphahebe.baseline-unified.v1 configuration.
# Deployment, artifacts, models, budgets and scoring stay in that configuration.
# This launcher does not reproduce retired matched #142/#151 protocols.
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: ALE_TASK=ahc027 PYTHON=/absolute/env/bin/python \
  bash examples/ale_bench/run_meta_harness.sh [validate|run] \
  --config /absolute/unified.yaml --output /absolute/fresh-output [--resume] [--set PATH=VALUE]

Method: meta_harness. Task: ALE_TASK.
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
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${ALE_TASK:?Set ALE_TASK to one ALE benchmark problem ID, for example ahc027}"
if [[ ! "$ALE_TASK" =~ ^ahc[0-9]{3}$ ]]; then
  echo "ALE_TASK must have the form ahcNNN" >&2
  exit 2
fi
exec "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "$command" "$@" \
  --set "method=meta_harness" --set "measurement.benchmark.name=ale_bench" \
  --set "measurement.benchmark.config.problem_ids=[$ALE_TASK]"
