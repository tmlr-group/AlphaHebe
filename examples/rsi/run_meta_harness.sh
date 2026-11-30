#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
mode="${1:-validate}"
if [[ "$mode" == --help || "$mode" == -h ]]; then
  echo 'Usage: CONFIG=... OUTPUT=... PROPOSER_BASE_URL=... bash examples/rsi/run_meta_harness.sh [validate|run] [--set PATH=VALUE]'
  echo 'CONFIG supplies an existing math/ALE source-artifact recipe; this wrapper selects the study proposer.'
  echo 'See docs/experiments/rsi-xiao.md for supported mutation entry points and deployment inputs.'
  exit 0
fi
[[ "$mode" == validate || "$mode" == run ]] || { echo 'Expected validate or run' >&2; exit 2; }
if [[ $# -gt 0 ]]; then shift; fi
: "${CONFIG:?Set the source-artifact recipe for the selected math/ALE solver adapter}"
: "${OUTPUT:?Set a fresh output directory}"
: "${PROPOSER_BASE_URL:?Set the Responses endpoint}"
exec "${PYTHON:-python}" -I "$repo_root/scripts/run_baseline.py" "$mode" \
  --config "$CONFIG" --output "$OUTPUT" \
  --set method=meta_harness --set internal_models.proposer.kind=codex \
  --set internal_models.proposer.model=gpt-6.1-terra \
  --set "internal_models.proposer.base_url=$PROPOSER_BASE_URL" \
  --set internal_models.proposer.api_key_env=PROPOSER_API_KEY \
  --set internal_models.proposer.reasoning_effort=medium \
  --set internal_models.proposer.context_window=131072 \
  --set internal_models.proposer.compact_at=98304 \
  --set internal_models.proposer.max_model_calls=20 \
  --set internal_models.proposer.output_tokens=32768 "$@"
