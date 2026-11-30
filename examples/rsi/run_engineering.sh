#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
mode="${1:-validate}"
if [[ "$mode" == --help || "$mode" == -h ]]; then
  echo 'Usage: SPLITS_JSON=... SYSTEM_PROMPT_FILE=... OUTPUT=... bash examples/rsi/run_engineering.sh [validate|run] [--set PATH=VALUE]'
  echo 'BENCHMARK=terminal_bench2|swe_bench; METHOD=none|meta_harness|tthe_frozen'
  echo 'No --config file is needed; the recipe is generated from the explicit JSON inputs.'
  echo 'Required: SPLITS_JSON, BENCHMARK_CONFIG_JSON, SOLVER_CONFIG_JSON, SYSTEM_PROMPT_FILE, SOLVER_BASE_URL, OUTPUT; optimization also requires PROPOSER_BASE_URL.'
  exit 0
fi
[[ "$mode" == validate || "$mode" == run ]] || { echo 'Expected validate or run' >&2; exit 2; }
if [[ $# -gt 0 ]]; then shift; fi
: "${SPLITS_JSON:?Set the frozen task-ID split file}"
: "${SYSTEM_PROMPT_FILE:?Set the task-native initial system prompt file}"
: "${OUTPUT:?Set a fresh run output directory}"
export SPLITS_JSON SYSTEM_PROMPT_FILE
"${PYTHON:-python}" "$repo_root/scripts/rsi_engineering_config.py" | \
  "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "$mode" \
  --config - --output "$OUTPUT" "$@"
