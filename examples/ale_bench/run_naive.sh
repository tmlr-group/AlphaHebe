#!/usr/bin/env bash
set -euo pipefail
# Edit experiment parameters here, or override their environment variables.
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash examples/ale_bench/run_naive.sh [validate|run] [--set PATH=VALUE] [--resume]
All experiment parameters are embedded below. No --config file is needed.
Deployment: PYTHON, MODEL, OPENAI_BASE_URL, OPENAI_API_KEY, PI_BIN, WORK_ROOT.
HARNESS_BACKEND=pi (default) or apollo_pi; SOLUTION_ROUNDS=18.
Apollo mode requires APOLLO_PYTHON and APOLLO_PACKAGE_SHA256. No resume.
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
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

# Solver budget notices apply to every method; generation/tool caps stay below.
token_budget_notice=true
context_window=131072
method=naive
task="${ALE_TASK:-ahc027}"
work_root="${WORK_ROOT:-${TMPDIR:-/tmp}/alphahebe-examples}"
output="${OUTPUT:-$work_root/$task-$method-$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p -m 700 "$work_root" "$work_root/processes"
model="${MODEL:-qwen3.8-27b-fp8}"
api_base="${OPENAI_BASE_URL:-http://127.0.0.1:18952/v1}"
pi_bin="${PI_BIN:-$(command -v pi || printf '%s' pi)}"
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
[[ "$task" =~ ^ahc[0-9]{3}$ ]] || { echo "ALE_TASK must have the form ahcNNN" >&2; exit 2; }
args+=(--set "measurement.benchmark.config.problem_ids=[$task]")
solution_rounds="${SOLUTION_ROUNDS:-18}"
harness_backend="${HARNESS_BACKEND:-pi}"
args+=(--solution-rounds "$solution_rounds" --set "measurement.benchmark.timeout_seconds=null")
case "$harness_backend" in
  pi) ;;
  apollo_pi)
    args+=(--apollo-python "${APOLLO_PYTHON:?Set APOLLO_PYTHON to the Apollo wheel environment interpreter}"
      --apollo-package-sha256 "${APOLLO_PACKAGE_SHA256:?Set APOLLO_PACKAGE_SHA256 to the measured approved package digest}") ;;
  *) echo "HARNESS_BACKEND must be pi or apollo_pi" >&2; exit 2 ;;
esac
# The quoted here-document is the complete recipe; overrides carry deployment values.
args+=(--set "target.config.token_budget_notice=$token_budget_notice"
  --set "target.config.context_window=$context_window")
exec "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "${args[@]}" "$@" \
  --config - --set "method=none" <<'CONFIG'
schema: alphahebe.baseline-unified.v1
method: none
mode: baseline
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
    max_turns: 18
    max_tool_calls: 16
artifact:
  kind: none
measurement:
  benchmark:
    name: ale_bench
    config:
      problem_ids:
      - ahc027
      lite_version: true
      code_language: cpp20
      execution_profile: docker
    scorer_config:
      public_num_seeds: 1
      private_num_seeds: 1
      execution_profile: docker
      submission_source: response
CONFIG
