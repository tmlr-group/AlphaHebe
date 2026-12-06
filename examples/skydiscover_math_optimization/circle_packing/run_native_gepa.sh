#!/usr/bin/env bash
# Direct model generation and the original native verifier; no automatic fallback.
set -euo pipefail
case "${1:-run}" in
  --help|-h|help)
    cat <<'HELP'
Usage: run_native_gepa.sh [validate|run] [--resume] [--set PATH=VALUE]
No --config file is needed. Set NATIVE_CATALOG, OUTPUT, MODEL, OPENAI_BASE_URL,
OPENAI_API_KEY and PYTHON. NATIVE_PYTHON selects the admitted native scorer.
This is direct model generation with the original native Circle Packing scorer;
it does not run Pi or the Podman experiment. Validate uses a separate output.
HELP
    exit 0 ;;
  validate|run) ;;
  *) printf '%s\n' "Expected validate or run; use --help" >&2; exit 2 ;;
esac
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mode="${1:-run}"
if [[ $# -gt 0 ]]; then shift; fi
: "${NATIVE_CATALOG:?Prepare the pinned Circle Packing native catalog first}"
: "${OUTPUT:?Set a new output path, or the original path with --resume}"
: "${MODEL:?Set the served model name}"
: "${OPENAI_BASE_URL:?Set the authorized model endpoint}"
python="${PYTHON:-python}"
native_python="${NATIVE_PYTHON:-$("$python" -I -c 'import sys; print(sys.executable)')}"
exec "$python" -I "$repo_root/scripts/run_baseline.py" "$mode" \
  --config - --output "$OUTPUT" \
  --set "target.model.name=$MODEL" --set "target.model.api_base=$OPENAI_BASE_URL" \
  --set "internal_models.reflection.model=$MODEL" \
  --set "internal_models.reflection.base_url=$OPENAI_BASE_URL" \
  --set "measurement.search.configuration.benchmark_config.catalog=$NATIVE_CATALOG" \
  --set "measurement.promotion.configuration.benchmark_config.catalog=$NATIVE_CATALOG" \
  --set "measurement.search.configuration.scorer_config.native.python=$native_python" \
  --set "measurement.promotion.configuration.scorer_config.native.python=$native_python" \
  "$@" <<'CONFIG'
schema: alphahebe.baseline-unified.v1
method: gepa
mode: optimization
target:
  harness: native_code
  model:
    name: supplied-model
    api_base: http://127.0.0.1:8000/v1
    api_key_env: OPENAI_API_KEY
  config:
    max_tokens: 8192
    request_timeout: 600
    temperature: 0
    max_retries: 0
    stream: true
    capture_logprobs: false
artifact:
  kind: prompt
  prompt: >-
    Your response is saved verbatim as a Python file. Start with import numpy as np.
    Return only complete executable Python source. Never use backticks, Markdown
    fences, prose or a numerical answer. Preserve run_packing() and the seed's output contract. Produce
    exactly 26 nonoverlapping circles inside the unit square. Use only numpy,
    scipy, math and the Python standard library. Keep computation bounded.
internal_models:
  reflection:
    model: supplied-model
    base_url: http://127.0.0.1:8000/v1
    max_tokens: 2048
    request_timeout_s: 600
search:
  iterations: 2
  max_trials: 12
measurement:
  search:
    configuration:
      benchmark_name: evox_native
      scorer_name: evox_native
      benchmark_config:
        catalog: supplied-catalog
        task_id: circle_packing_square
        authority: search
      scorer_config:
        native:
          python: supplied-python
          timeout_seconds: 60
      num_samples: 1
      task_retries: 0
      max_concurrent: 1
    imports:
      - alphadiana.benchmarks.skydiscover.benchmark
      - alphadiana.benchmarks.skydiscover.scorer
      - alphahebe.integrations.diana.harnesses.native_code
    timeout_seconds: 720
  promotion:
    configuration:
      benchmark_name: evox_native
      scorer_name: evox_native
      benchmark_config:
        catalog: supplied-catalog
        task_id: circle_packing_square
        authority: promotion
      scorer_config:
        native:
          python: supplied-python
          timeout_seconds: 60
      num_samples: 1
      task_retries: 0
      max_concurrent: 1
    imports:
      - alphadiana.benchmarks.skydiscover.benchmark
      - alphadiana.benchmarks.skydiscover.scorer
      - alphahebe.integrations.diana.harnesses.native_code
    timeout_seconds: 720
budgets:
  solver_calls: 24
  target_measurements: 24
  reflection_calls: 8
  wall_seconds: 3600
  output_tokens: 8192
run_budget:
  search_measurements: 32
  promotion_measurements: 2
  reflection_calls: 16
  wall_seconds: 7200
CONFIG
