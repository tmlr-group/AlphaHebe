#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash examples/ale_bench/run_meta_harness.sh [validate|run] [--set PATH=VALUE] [--resume]
No --config file is needed. Edit the settings and embedded YAML in this file.
Math: 100 solves (10 per block), 16 tools/solve. ALE: 30 solves (3 per block), 32 tools/solve.
Required: PI_IMAGE, OPENAI_BASE_URL; math also requires SKYDISCOVER_ROOT.
Default proposer: local Codex login, CODEX_BRIDGE_CONFIG_JSON and CODEX_BRIDGE_TOKEN.
PROPOSER_KIND=codex selects PROPOSER_BASE_URL and PROPOSER_API_KEY instead.
MODEL defaults to qwen3.8-27b-fp8; other models require SOLVER_CONFIG_JSON.
HARNESS_EDIT_ROUTE defaults to vanilla. Use a fresh HARNESS_WORKSPACE for another route.
Recovery: OUTPUT=/original/run bash this-script run --recover preserves its frozen plan.
Set PYTHON, SEED, OUTPUT and WORK_ROOT as needed. Default mode: validate.
HELP
  exit 0
fi
mode=validate
if [[ "${1:-}" == validate || "${1:-}" == run ]]; then mode="$1"; shift; fi
for arg in "$@"; do
  [[ "$arg" != --config && "$arg" != --config=* ]] || { echo 'Use --set or deployment inputs' >&2; exit 2; }
done
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

# Solver budget notices apply to every method; generation/tool caps stay below.
token_budget_notice=true
context_window=131072
python="${PYTHON:-python}"
for arg in "$@"; do
  if [[ "$arg" == --recover ]]; then
    : "${OUTPUT:?Set OUTPUT to the original experiment directory}"
    # Recovery reads the frozen plan before requiring today's deployment defaults.
    exec "$python" -I "$repo_root/scripts/run_baseline.py" "$mode" --config - \
      --output "$OUTPUT" --resume --recover <<<'{}'
  fi
done
: "${PI_IMAGE:?Set the installed Pi 1.5.0 image digest}"
: "${OPENAI_BASE_URL:?Set the solver endpoint}"
model="${MODEL:-qwen3.8-27b-fp8}"
seed="${SEED:-0}"
tools_per_solve=32
assistant_turns_per_solve=33
tool_timeout_seconds=600
work_root="${WORK_ROOT:-${TMPDIR:-/tmp}/alphahebe-examples}"
output="${OUTPUT:-$work_root/ale-meta-$(date +%Y%m%d-%H%M%S)-$$}"
args=("$mode" --output "$output" --set "target.image=$PI_IMAGE"
  --set "target.model.name=$model" --set "target.model.api_base=$OPENAI_BASE_URL")
# Optional deployment profile; solver controls below still bind the experiment budget.
if [[ -n "${SOLVER_CONFIG_JSON:-}" ]]; then
  profile="$("$python" - "$SOLVER_CONFIG_JSON" <<'JSON'
import json, sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text())
if (value.get("context_window") != 131072 or value.get("reasoning") != "medium"
        or value.get("runtime_settings", {}).get("output_budget") != "remaining_context"):
    raise SystemExit("Solver profile requires medium reasoning and the 131072 remaining-context rule")
print(json.dumps(value))
JSON
)"
  args+=(--set "target.config=$profile")
elif [[ "$model" != qwen3.8-27b-fp8 ]]; then
  echo 'Set SOLVER_CONFIG_JSON to the selected model qualified Pi profile' >&2
  exit 2
else
  args+=(--set "target.config.runtime_settings.sampling.seed=$seed")
fi
args+=(--set target.config.runtime=podman --set target.config.network_isolation=true
  --set target.config.timeout=null --set "target.config.bash_timeout=$tool_timeout_seconds"
  --set "target.config.max_tool_calls=$tools_per_solve" --set "target.config.max_turns=$assistant_turns_per_solve")
# Prepare a standalone editable harness; existing run workspaces are never rewritten.
edit_route="${HARNESS_EDIT_ROUTE:-vanilla}"
case "$edit_route" in
  vanilla) source_scope=full_harness; entrypoint=harness.json ;;
  candidate_ts) source_scope=entrypoint; entrypoint=candidate.ts ;;
  *) echo 'HARNESS_EDIT_ROUTE must be vanilla or candidate_ts' >&2; exit 2 ;;
esac
if [[ -n "${HARNESS_EDIT_SCOPE:-}" && "$HARNESS_EDIT_SCOPE" != "$source_scope" ]]; then
  echo 'HARNESS_EDIT_ROUTE conflicts with HARNESS_EDIT_SCOPE' >&2
  exit 2
fi
workspace="${HARNESS_WORKSPACE:-$output-seed}"
if [[ ! -e "$workspace" ]]; then
  mkdir -p "$workspace"
  git -C "$workspace" init -q
  if [[ "$edit_route" == vanilla ]]; then
    cat > "$workspace/harness.json" <<'MANIFEST'
{
  "schema": "diana.pi-harness-bundle.v1",
  "extension": "extension.ts",
  "system_prompt": "system.md",
  "system_prompt_mode": "append",
  "pi_overrides": {}
}
MANIFEST
    : > "$workspace/system.md"
    printf '%s\n' 'export default function (pi) {}' > "$workspace/extension.ts"
  else
    printf '%s\n' 'export default function (pi) { pi.on("session_start", async () => {}); }' > "$workspace/candidate.ts"
  fi
  git -C "$workspace" add .
  git -C "$workspace" -c user.name=Hebe -c user.email=hebe@example.invalid commit -qm 'Initial Pi harness'
fi
[[ -f "$workspace/$entrypoint" ]] || {
  echo 'Prepare a fresh harness workspace for the selected edit route; do not migrate a live run' >&2
  exit 2
}
workspace="$(cd -- "$workspace" && pwd)"
args+=(--set "artifact.edit_route=$edit_route" --set "artifact.source.edit_scope=$source_scope"
  --set "artifact.source.entrypoint=$entrypoint" --set "artifact.source.workspace=$workspace")
# Proposer settings are configured here; the descriptor supplies bridge deployment details.
proposer_kind="${PROPOSER_KIND:-codex_remote}"
proposer_model=gpt-6.1-terra
proposer_effort=medium
proposer_calls=32
proposer_output_tokens=65536
case "$proposer_kind" in
  codex_remote)
    : "${CODEX_BRIDGE_CONFIG_JSON:?Set the frozen local Codex bridge descriptor}"
    proposer_json="$("$python" - "$CODEX_BRIDGE_CONFIG_JSON" "$proposer_model" "$proposer_effort" "$proposer_calls" "$proposer_output_tokens" <<'JSON'
import json, sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text())
expected = dict(kind="codex_remote", model=sys.argv[2], reasoning_effort=sys.argv[3],
                max_model_calls=int(sys.argv[4]), output_tokens=int(sys.argv[5]),
                output_budget_policy="observe_then_reject")
if any(value.get(key) != item for key, item in expected.items()):
    raise SystemExit("Bridge descriptor differs from the configured proposer profile")
print(json.dumps(value))
JSON
)"
    args+=(--set "internal_models.proposer=$proposer_json")
    ;;
  codex)
    : "${PROPOSER_BASE_URL:?Set the Codex Responses endpoint}"
    args+=(--set internal_models.proposer.kind=codex
      --set "internal_models.proposer.model=$proposer_model"
      --set "internal_models.proposer.reasoning_effort=$proposer_effort"
      --set "internal_models.proposer.base_url=$PROPOSER_BASE_URL"
      --set internal_models.proposer.api_key_env=PROPOSER_API_KEY
      --set "internal_models.proposer.max_model_calls=$proposer_calls"
      --set "internal_models.proposer.output_tokens=$proposer_output_tokens")
    ;;
  *) echo 'PROPOSER_KIND must be codex_remote or codex' >&2; exit 2 ;;
esac
ale_task="${ALE_TASK:-ahc027}"
[[ "$ale_task" =~ ^ahc[0-9]{3}$ ]] || { echo 'ALE_TASK must have the form ahcNNN' >&2; exit 2; }
args+=(--set "measurement.search.configuration.benchmark_config.problem_ids=[$ale_task]")
# The full recipe stays in this Bash file; the shared runner owns execution.
args+=(--set "target.config.token_budget_notice=$token_budget_notice"
  --set "target.config.context_window=$context_window")
exec "$python" -I "$repo_root/scripts/run_baseline.py" "${args[@]}" "$@" --config - <<CONFIG
schema: alphahebe.baseline-unified.v1
method: meta_harness
mode: optimization
target:
  harness: pi
  version: 1.5.0
  runtime: podman
  image: SET_PI_IMAGE
  model:
    name: qwen3.8-27b-fp8
    api_base: SET_OPENAI_BASE_URL
    api_key_env: OPENAI_API_KEY
  config:
    token_budget_notice: true
    context_window: 131072
    reasoning: medium
    runtime_settings:
      context_window: 131072
      output_budget: remaining_context
      reasoning: medium
      sampling:
        temperature: 1
        top_p: 0.95
        top_k: 20
        seed: 0
      compaction:
        enabled: true
        reserve_tokens: 16384
        keep_recent_tokens: 20000
      transient_retries: 0
    runtime: podman
    network_isolation: true
    timeout: null
    bash_timeout: $tool_timeout_seconds
    max_tool_calls: $tools_per_solve
    max_turns: $assistant_turns_per_solve
artifact:
  kind: source
  edit_route: vanilla
  edit_scope: harness
  source:
    workspace: SET_HARNESS_WORKSPACE
    entrypoint: harness.json
    edit_scope: full_harness
internal_models:
  proposer: {}
optimizer:
  objective: Improve the harness using only same-task public solver history.
search:
  iterations: 9
  max_trials: 10
measurement:
  solution_start: best
  search_only: true
  search:
    timeout_seconds: null
    configuration:
      benchmark_name: ale_bench
      scorer_name: ale_bench
      num_samples: 1
      task_retries: 0
      max_concurrent: 1
      benchmark_config:
        problem_ids: [ahc027]
        lite_version: false
        code_language: cpp20
        judge_version: '202301'
        execution_profile: docker
      scorer_config:
        evaluation_mode: private
        submission_source: workspace
        record_case_results: true
        public_num_seeds: 50
        execution_profile: docker
        num_workers: 8
      ale_feedback:
        rounds: 3
        parallel_judges: 8
CONFIG
