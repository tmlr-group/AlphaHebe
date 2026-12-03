#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash examples/ale_bench/run_fixed_opencode.sh [validate|run] [--set PATH=VALUE]
No --config file is needed. The recipe uses OpenCode 2.4.1 with five public
feedback rounds and response-source judging.
Deployment: PYTHON, MODEL, OPENAI_BASE_URL, OPENCODE_CONTROLLER_IMAGE, WORK_ROOT.
Use OUTPUT_BUDGET, MAX_TOKENS, CONTEXT_LIMIT, SOLVER_TIMEOUT and ALE_TASK to override settings.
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
task="${ALE_TASK:-ahc027}"
[[ "$task" =~ ^ahc[0-9]{3}$ ]] || { echo "ALE_TASK must have the form ahcNNN" >&2; exit 2; }
work_root="${WORK_ROOT:-${TMPDIR:-/tmp}/alphahebe-examples}"
output="${OUTPUT:-$work_root/$task-fixed-opencode-$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p -m 700 "$work_root"
model="${MODEL:-qwen3.8-27b-fp8}"
api_base="${OPENAI_BASE_URL:-http://127.0.0.1:19400/v1}"
controller_image="${OPENCODE_CONTROLLER_IMAGE:-alphadiana-opencode-podman:2.4.1}"
max_tokens="${MAX_TOKENS:-32000}"
output_budget="${OUTPUT_BUDGET:-remaining_context}"
context_limit="${CONTEXT_LIMIT:-131072}"
solver_timeout="${SOLVER_TIMEOUT:-600}"
measurement_timeout="${TOTAL_TIMEOUT:-$((solver_timeout * 5 + 1800))}"
seed="${SEED:-0}"
args=("$command" --output "$output"
  --set "target.model.name=$model" --set "target.model.api_base=$api_base"
  --set "target.config.controller_image=$controller_image"
  --set "target.config.opencode_version=2.4.1"
  --set "target.config.context_limit=$context_limit"
  --set "target.config.output_budget=$output_budget"
  --set "target.config.timeout=$solver_timeout"
  --set "measurement.timeout_seconds=$measurement_timeout"
  --set "measurement.benchmark.config.problem_ids=[$task]")
if [[ "$output_budget" == "fixed" ]]; then
  args+=(--set "target.config.max_tokens=$max_tokens")
fi
if [[ "$model" == "qwen3.8-27b-fp8" ]]; then
  args+=(--set "target.config.seed=$seed")
fi
if [[ "$model" == "qwen3.8-27b-fp8" ]]; then
  args+=(--set target.config.enable_thinking=true
    --set target.config.temperature=1.0
    --set target.config.top_p=0.95
    --set target.config.top_k=20)
fi
exec "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "${args[@]}" "$@" \
  --config - <<'CONFIG'
schema: alphahebe.baseline-unified.v1
method: none
mode: baseline
target:
  harness: opencode
  runtime: podman
  model:
    name: qwen3.8-27b-fp8
    api_base: http://127.0.0.1:19400/v1
    api_key_env: OPENAI_API_KEY
  config:
    token_budget_notice: true
    context_window: 131072
    opencode_version: "2.4.1"
    controller_image: alphadiana-opencode-podman:2.4.1
    controller_network: host
    fresh_session: true
    persistent_memory: false
    context_limit: 131072
    output_budget: remaining_context
    compaction_reserve_tokens: 16384
    timeout: 600
    seed: 0
    max_tool_calls: 32
    agent: hebe-qwen-fixed
    agent_md_content: |-
      ---
      steps: 33
      permission:
        webfetch: deny
        websearch: deny
      ---
      Follow the task instructions. Reserve the final step for the complete answer.
    system_prompt: >-
      Solve the ALE task. Use tools from the first step. Keep non-tool reasoning
      concise and do not reproduce the full source in reasoning. Write the complete
      C++20 submission to /tmp/solution.cpp, compile it, run at least one local
      check, and revise it only from supplied public feedback. Return the complete
      final source in one fenced code block.
measurement:
  benchmark:
    name: ale_bench
    provenance_mode: source_snapshot
    config:
      problem_ids:
        - ahc027
      lite_version: false
      code_language: cpp20
      execution_profile: docker
    scorer_config:
      evaluation_mode: private
      record_case_results: true
      submission_source: response
    ale_feedback:
      rounds: 5
      parallel_judges: 1
  concurrency: 1
acceptance:
  promotion: disabled
CONFIG
