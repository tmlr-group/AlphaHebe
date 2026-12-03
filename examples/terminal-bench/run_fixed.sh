#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash examples/terminal-bench/run_fixed.sh [validate|run] [--set PATH=VALUE]
No --config file is needed. Edit the settings and embedded YAML in this file.
Required: SPLITS_JSON, BENCHMARK_CONFIG_JSON, SOLVER_CONFIG_JSON,
          SYSTEM_PROMPT_FILE, SOLVER_BASE_URL, OUTPUT.
Optimization defaults to local Codex login: CODEX_BRIDGE_CONFIG_JSON and CODEX_BRIDGE_TOKEN.
PROPOSER_KIND=codex selects PROPOSER_BASE_URL and PROPOSER_API_KEY instead.
Set PYTHON, SOLVER_MODEL, SOLVER_VERSION and SEED for the prepared native agent.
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
: "${SPLITS_JSON:?Set the frozen task-ID split file}"
: "${BENCHMARK_CONFIG_JSON:?Set the benchmark dataset and scoring settings}"
: "${SOLVER_CONFIG_JSON:?Set the native solver settings}"
: "${SYSTEM_PROMPT_FILE:?Set the task-native initial system prompt file}"
: "${SOLVER_BASE_URL:?Set the solver endpoint}"
: "${OUTPUT:?Set a fresh run output directory}"
# Frozen split sizes; batch size, epochs and candidate count are in the recipe below.
train_size=18
validation_size=18
test_size=53
"$python" - "$SPLITS_JSON" "$train_size" "$validation_size" "$test_size" <<'JSON'
import json, sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text())
names = ("train", "validation", "test")
counts = tuple(map(int, sys.argv[2:]))
if set(value) != set(names) or any(len(value[k]) != n for k, n in zip(names, counts)):
    raise SystemExit(f"SPLITS_JSON requires train/validation/test counts {counts}")
JSON
# JSON/text reads serialize external assets only; all experiment settings are visible here.
read_json() {
  "$python" -c 'import json,sys; from pathlib import Path; value=json.loads(Path(sys.argv[1]).read_text()); print(json.dumps(value[sys.argv[2]] if len(sys.argv) > 2 else value))' "$@"
}
benchmark_config="$(read_json "$BENCHMARK_CONFIG_JSON")"
prompt="$("$python" -c 'import json,sys; from pathlib import Path; print(json.dumps(Path(sys.argv[1]).read_text()))' "$SYSTEM_PROMPT_FILE")"
args=("$mode" --output "$OUTPUT"
  --set "target.model.name=${SOLVER_MODEL:-qwen3.8-27b-fp8}"
  --set "target.model.api_base=$SOLVER_BASE_URL" --set "target.version=\"${SOLVER_VERSION:-2}\""
  --set "target.config=$(read_json "$SOLVER_CONFIG_JSON")"
  --set "artifact.prompt=$prompt" --set "measurement.engineering.seed=${SEED:-0}")
# Explicit Qwen experiment seeds also reach solver sampling.
if [[ -n "${SEED:-}" && "${SOLVER_MODEL:-qwen3.8-27b-fp8}" == qwen3.8-27b-fp8 ]]; then
  args+=(--set "target.config.seed=$SEED")
fi
for split in train validation test; do
  args+=(--set "measurement.engineering.$split.configuration.benchmark_config=$benchmark_config"
    --set "measurement.engineering.$split.configuration.benchmark_config.task_ids=$(read_json "$SPLITS_JSON" "$split")")
done
# The full recipe stays in this Bash file; the shared runner owns execution.
args+=(--set "target.config.token_budget_notice=$token_budget_notice"
  --set "target.config.context_window=$context_window")
exec "$python" -I "$repo_root/scripts/run_baseline.py" "${args[@]}" "$@" --config - <<'CONFIG'
schema: alphahebe.baseline-unified.v1
method: none
mode: baseline
target:
  harness: terminus2_native
  runtime: diana
  version: '2'
  model:
    name: qwen3.8-27b-fp8
    api_base: SET_SOLVER_BASE_URL
    api_key_env: SOLVER_API_KEY
  config:
    token_budget_notice: true
    context_window: 131072
artifact:
  kind: prompt
  prompt: SET_SYSTEM_PROMPT_FILE
measurement:
  engineering:
    batch_size: 9
    epochs: 3
    seed: 0
    train:
      configuration:
        benchmark_name: terminal_bench2
        scorer_name: terminal_bench2
        benchmark_config: {}
        num_samples: 1
        task_retries: 0
      timeout_seconds: null
    validation:
      configuration:
        benchmark_name: terminal_bench2
        scorer_name: terminal_bench2
        benchmark_config: {}
        num_samples: 1
        task_retries: 0
      timeout_seconds: null
    test:
      configuration:
        benchmark_name: terminal_bench2
        scorer_name: terminal_bench2
        benchmark_config: {}
        num_samples: 1
        task_retries: 0
      timeout_seconds: null
CONFIG
