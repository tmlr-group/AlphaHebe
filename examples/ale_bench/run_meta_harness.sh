#!/usr/bin/env bash
set -euo pipefail
# Edit experiment parameters here, or override their environment variables.
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash examples/ale_bench/run_meta_harness.sh [validate|run] [--set PATH=VALUE] [--resume]
All experiment parameters are embedded below. No --config file is needed.
Deployment: PYTHON, MODEL, OPENAI_BASE_URL, OPENAI_API_KEY, PI_BIN, WORK_ROOT.
Proposer: PROPOSER_KIND=structured_chat|codex, PROPOSER_MODEL, PROPOSER_BASE_URL.
Codex uses PROPOSER_API_KEY and defaults to GPT-6.1-Terra medium.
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
method=meta_harness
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
args+=(--set "search.iterations=$iterations" --set "search.max_trials=$max_trials")
proposer_kind="${PROPOSER_KIND:-structured_chat}"
args+=(--set "internal_models.proposer.kind=$proposer_kind")
case "$proposer_kind" in
  structured_chat)
    args+=(--set "internal_models.proposer.model=${PROPOSER_MODEL:-$model}"
      --set "internal_models.proposer.base_url=${PROPOSER_BASE_URL:-$api_base}")
    ;;
  codex)
    : "${PROPOSER_BASE_URL:?Set the Codex Responses endpoint}"
    args+=(--set "internal_models.proposer.model=${PROPOSER_MODEL:-gpt-6.1-terra}"
      --set "internal_models.proposer.base_url=$PROPOSER_BASE_URL"
      --set internal_models.proposer.api_key_env=PROPOSER_API_KEY
      --set internal_models.proposer.reasoning_effort=medium
      --set internal_models.proposer.max_model_calls=20
      --set internal_models.proposer.output_tokens=32768)
    ;;
  *) echo 'PROPOSER_KIND must be structured_chat or codex' >&2; exit 2 ;;
esac
workspace="${HARNESS_WORKSPACE:-$output-seed}"
if [[ ! -e "$workspace" ]]; then
  mkdir -p "$workspace"
  git -C "$workspace" init -q
  cat > "$workspace/candidate.ts" <<'SEED'
// Initial fixed Pi extension; Meta-Harness may evolve this file.
export default function (pi) {
  pi.on("session_start", async () => {});
}
SEED
  git -C "$workspace" add candidate.ts
  git -C "$workspace" -c user.name=Hebe -c user.email=hebe@example.invalid commit -qm 'Initial Pi harness'
fi
workspace="$(cd -- "$workspace" && pwd)"
args+=(--set "artifact.source.workspace=$workspace")
# The quoted here-document is the complete recipe; overrides carry deployment values.
exec "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "${args[@]}" "$@" \
  --config - --set "method=meta_harness" <<'CONFIG'
schema: alphahebe.baseline-unified.v1
method: meta_harness
mode: optimization
target:
  harness: pi
  runtime: process
  model:
    name: qwen3.8-27b-fp8
    api_base: http://127.0.0.1:18952/v1
    api_key_env: OPENAI_API_KEY
  config:
    pi_bin: /absolute/path/to/pi
    process_root: /absolute/private/process-root
    max_tokens: 8192
    timeout: 600
    max_turns: 18
    max_tool_calls: 16
artifact:
  kind: source
  source:
    workspace: /absolute/clean/source
    entrypoint: candidate.ts
internal_models:
  proposer:
    kind: structured_chat
    base_url: http://127.0.0.1:18952/v1
    model: qwen3.8-27b-fp8
search:
  iterations: 2
  max_trials: 12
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
optimizer:
  objective: Improve the single public problem without changing protected evaluation.
run_budget:
  search_measurements: 32
  promotion_measurements: 2
  proposer_calls: 2
  wall_seconds: 7200
CONFIG
