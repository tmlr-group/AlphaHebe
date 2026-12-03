#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash examples/skydiscover_math_optimization/minimizing_max_min_dist/2/run_meta_harness.sh [validate|run] [--set PATH=VALUE] [--resume]
No --config file is needed. This is the formal 10-block Meta-Harness recipe.
Math: 100 solves (10 per block), 16 tools/solve. ALE: 30 solves (3 per block), 32 tools/solve.
Required: PYTHON, PI_IMAGE (Pi 1.5.0 sha256), OPENAI_BASE_URL, CODEX_BRIDGE_CONFIG_JSON.
Math also requires SKYDISCOVER_ROOT at the pinned revision. ALE_TASK selects ahcNNN.
MODEL defaults to qwen3.8-27b-fp8; other models require SOLVER_CONFIG_JSON.
Proposer: GPT-6.1-Terra medium + Codex, existing local ChatGPT login, native context/compaction.
Experiment default: vanilla edits the full Pi harness source bundle.
Use a fresh HARNESS_WORKSPACE; route changes require an explicit configuration choice.
Set SEED, OUTPUT, WORK_ROOT, HARNESS_WORKSPACE as needed. Default mode: validate.
HELP
  exit 0
fi
mode=validate
if [[ "${1:-}" == validate || "${1:-}" == run ]]; then mode="$1"; shift; fi
for arg in "$@"; do
  [[ "$arg" != --config && "$arg" != --config=* ]] || { echo 'Use --set or deployment inputs' >&2; exit 2; }
done
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
: "${PI_IMAGE:?Set the installed Pi 1.5.0 image digest}"
: "${OPENAI_BASE_URL:?Set the solver endpoint}"
work_root="${WORK_ROOT:-${TMPDIR:-/tmp}/alphahebe-examples}"
output="${OUTPUT:-$work_root/minimizing_max_min_dist-2-meta-$(date +%Y%m%d-%H%M%S)-$$}"
export HARNESS_EDIT_ROUTE="${HARNESS_EDIT_ROUTE:-vanilla}"
export HARNESS_WORKSPACE="${HARNESS_WORKSPACE:-$output-seed}"
"${PYTHON:-python}" "$repo_root/scripts/meta_harness_config.py" --task math/minimizing_max_min_dist/2 | \
  "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "$mode" \
  --config - --output "$output" "$@"
