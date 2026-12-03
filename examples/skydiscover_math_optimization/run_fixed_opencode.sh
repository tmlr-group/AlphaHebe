#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash examples/skydiscover_math_optimization/run_fixed_opencode.sh [validate|run] [--set PATH=VALUE]
No --config file is needed. SKYDISCOVER_ROOT must name the pinned clean checkout.
Deployment: PYTHON, MODEL, OPENAI_BASE_URL, OPENCODE_CONTROLLER_IMAGE, WORK_ROOT.
Use SKYDISCOVER_TASK, OUTPUT_BUDGET, MAX_TOKENS, CONTEXT_LIMIT and SOLVER_TIMEOUT to override settings.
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
task="${SKYDISCOVER_TASK:-math/circle_packing}"
work_root="${WORK_ROOT:-${TMPDIR:-/tmp}/alphahebe-examples}"
output="${OUTPUT:-$work_root/${task//\//-}-fixed-opencode-$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p -m 700 "$work_root"
model="${MODEL:-qwen3.8-27b-fp8}"
api_base="${OPENAI_BASE_URL:-http://127.0.0.1:19400/v1}"
controller_image="${OPENCODE_CONTROLLER_IMAGE:-alphadiana-opencode-podman:2.4.1}"
max_tokens="${MAX_TOKENS:-32000}"
output_budget="${OUTPUT_BUDGET:-remaining_context}"
context_limit="${CONTEXT_LIMIT:-131072}"
solver_timeout="${SOLVER_TIMEOUT:-600}"
seed="${SEED:-0}"
sky_root="${SKYDISCOVER_ROOT:?Set SKYDISCOVER_ROOT to the clean pinned SkyDiscover checkout}"
args=("$command" --output "$output"
  --set "target.model.name=$model" --set "target.model.api_base=$api_base"
  --set "target.config.controller_image=$controller_image"
  --set "target.config.opencode_version=2.4.1"
  --set "target.config.context_limit=$context_limit"
  --set "target.config.output_budget=$output_budget"
  --set "target.config.timeout=$solver_timeout")
if [[ "$output_budget" == "fixed" ]]; then
  args+=(--set "target.config.max_tokens=$max_tokens")
fi
if [[ "$model" == "qwen3.8-27b-fp8" ]]; then
  args+=(--set "target.config.seed=$seed")
fi
args+=(--skydiscover-root "$sky_root" --skydiscover-task "$task")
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
    fresh_session: false
    persistent_memory: false
    context_limit: 131072
    output_budget: remaining_context
    compaction_reserve_tokens: 16384
    timeout: 600
    seed: 0
    tool_call: true
    max_tool_calls: 16
    system_prompt: >-
      You are an expert mathematical programmer. Use the available tools to
      inspect, edit, and execute candidate programs. Your final assistant
      message must contain exactly one fenced Python code block containing the
      complete runnable program requested by the task. Do not include any other
      fenced code block, pseudo-code, diff, shell fragment, explanation before
      the code, or numeric boxed answer. After the final tool call, stop analysis
      immediately and emit that code block as the very next assistant message.
      Do not write <think>, prose, or another code block in the final response.
    agent: hebe-qwen-fixed
    agent_md_content: |-
      ---
      steps: 18
      permission:
        webfetch: deny
        websearch: deny
      ---
      Follow the task instructions and reserve the final step for delivery.
      The final message must contain exactly one complete Python fenced block
      and no exploratory code blocks. After the final tool call, stop analysis
      and deliver the source only; do not continue reasoning in the final response.
measurement:
  benchmark:
    name: evox_problems
    provenance_mode: source_snapshot
    config: {}
  concurrency: 1
acceptance:
  promotion: disabled
CONFIG
