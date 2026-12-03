#!/usr/bin/env bash
set -euo pipefail
# Edit experiment parameters here, or override their environment variables.
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash examples/skydiscover_math_optimization/sums_diffs_finite_sets/run_aflow.sh [validate|run] [--set PATH=VALUE] [--resume]
All experiment parameters are embedded below. No --config file is needed.
Evolution accepts SOLUTION_START=best|original and --set measurement.solution_rounds=N.
Deployment: PYTHON, MODEL, OPENAI_BASE_URL, OPENAI_API_KEY, PI_BIN, WORK_ROOT.
SkyDiscover: set SKYDISCOVER_ROOT to the clean pinned upstream checkout.
AFLOW_ROOT must name the pinned AFlow checkout.
HELP
  exit 0
fi
command=run
if [[ "${1:-}" == "validate" || "${1:-}" == "run" ]]; then command="$1"; shift; fi
for arg in "$@"; do
  if [[ "$arg" == --config || "$arg" == --config=* ]]; then
    echo "Edit this script's parameters or use --set; no external --config is needed" >&2
    exit 2
  fi
done
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"

# Solver budget notices apply to every method; generation/tool caps stay below.
token_budget_notice=true
context_window=131072
method=aflow
task="sums_diffs_finite_sets"
work_root="${WORK_ROOT:-${TMPDIR:-/tmp}/alphahebe-examples}"
output="${OUTPUT:-$work_root/$task-$method-$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p -m 700 "$work_root" "$work_root/processes"
model="${MODEL:-qwen3.8-27b-fp8}"
api_base="${OPENAI_BASE_URL:-http://127.0.0.1:18952/v1}"
pi_bin="${PI_BIN:-$(command -v pi || printf '%s' pi)}"
solution_start="${SOLUTION_START:-}"
solution_rounds="${SOLUTION_ROUNDS:-}"
iterations="${ITERATIONS:-2}"
max_trials="${MAX_TRIALS:-12}"
max_tokens="${MAX_TOKENS:-8192}"
solver_timeout="${SOLVER_TIMEOUT:-600}"
max_turns="${MAX_TURNS:-18}"
max_tool_calls="${MAX_TOOL_CALLS:-16}"
args=("$command" --output "$output"
  --set "target.model.name=$model" --set "target.model.api_base=$api_base"
  --set "target.config.pi_bin=$pi_bin" --set "target.config.process_root=$work_root/processes"
  --set "target.config.max_tokens=$max_tokens" --set "target.config.timeout=$solver_timeout"
  --set "target.config.max_turns=$max_turns" --set "target.config.max_tool_calls=$max_tool_calls")
# Leave independent-sample recipes intact unless sequential evolution is selected.
if [[ -n "$solution_start" || -n "$solution_rounds" ]]; then
  args+=(--set "measurement.solution_start=${solution_start:-original}"
    --set "measurement.solution_rounds=${solution_rounds:-1}")
fi
sky_root="${SKYDISCOVER_ROOT:?Set SKYDISCOVER_ROOT to the clean pinned SkyDiscover checkout}"
args+=(--skydiscover-root "$sky_root" --skydiscover-task "math/sums_diffs_finite_sets")
args+=(--set "search.iterations=$iterations" --set "search.max_trials=$max_trials")
args+=(--set "internal_models.reflection.model=$model" --set "internal_models.reflection.base_url=$api_base")
args+=(--set "optimizer.root=${AFLOW_ROOT:?Set AFLOW_ROOT to the pinned AFlow checkout}")
# The quoted here-document is the complete recipe; overrides carry deployment values.
args+=(--set "target.config.token_budget_notice=$token_budget_notice"
  --set "target.config.context_window=$context_window")
exec "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "${args[@]}" "$@" \
  --config - --set "method=aflow" <<'CONFIG'
schema: alphahebe.baseline-unified.v1
method: aflow
mode: optimization
target:
  harness: pi
  runtime: process
  model:
    name: qwen3.8-27b-fp8
    api_base: http://127.0.0.1:18952/v1
    api_key_env: OPENAI_API_KEY
  config:
    token_budget_notice: true
    context_window: 131072
    pi_bin: /absolute/path/to/pi
    process_root: /absolute/private/process-root
    max_tokens: 8192
    timeout: 600
    system_prompt: Solve the task.
    max_turns: 18
    max_tool_calls: 16
artifact:
  kind: workflow
  edit_route: vanilla
  edit_scope: workflow
  workflow:
    draft_guidance: ""
    steps: []
internal_models:
  reflection:
    model: qwen3.8-27b-fp8
    base_url: http://127.0.0.1:18952/v1
    max_tokens: 2048
search:
  iterations: 2
  max_trials: 12
measurement:
  benchmark:
    name: evox_problems
    config: {}
optimizer:
  root: /absolute/pinned/aflow
  mutable_paths:
  - - config
    - pi_workflow
run_budget:
  search_measurements: 32
  promotion_measurements: 2
  reflection_calls: 16
  wall_seconds: 7200
CONFIG
