#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
mode="${1:-validate}"
if [[ "$mode" == --help || "$mode" == -h ]]; then
  cat <<'HELP'
Usage: bash examples/terminal-bench/run_fixed.sh [validate|run] [--set PATH=VALUE]
No --config file is needed; the recipe uses explicit JSON deployment inputs.
Required: SPLITS_JSON, BENCHMARK_CONFIG_JSON, SOLVER_CONFIG_JSON,
          SYSTEM_PROMPT_FILE, SOLVER_BASE_URL, OUTPUT.
Fixed uses no proposer credentials or runtime.
Select SOLVER_MODEL and SOLVER_VERSION for the prepared native agent.
HELP
  exit 0
fi
[[ "$mode" == validate || "$mode" == run ]] || { echo 'Expected validate or run' >&2; exit 2; }
if [[ $# -gt 0 ]]; then shift; fi
for arg in "$@"; do
  if [[ "$arg" == --config || "$arg" == --config=* ]]; then
    echo 'Use JSON deployment inputs or --set; no external --config is needed' >&2
    exit 2
  fi
done
: "${SPLITS_JSON:?Set the frozen task-ID split file}"
: "${BENCHMARK_CONFIG_JSON:?Set the benchmark dataset and scoring settings}"
: "${SOLVER_CONFIG_JSON:?Set the native solver settings}"
: "${SYSTEM_PROMPT_FILE:?Set the task-native initial system prompt file}"
: "${SOLVER_BASE_URL:?Set the solver endpoint}"
: "${OUTPUT:?Set a fresh run output directory}"
export SPLITS_JSON BENCHMARK_CONFIG_JSON SOLVER_CONFIG_JSON SYSTEM_PROMPT_FILE SOLVER_BASE_URL
cli_args=()
if [[ -n "${SEED:-}" ]]; then
  cli_args+=(--set "target.config.seed=$SEED")
fi
"${PYTHON:-python}" "$repo_root/scripts/engineering_config.py" \
  --benchmark terminal_bench2 --method none | \
  "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "$mode" \
  --config - --output "$OUTPUT" "${cli_args[@]}" "$@"
