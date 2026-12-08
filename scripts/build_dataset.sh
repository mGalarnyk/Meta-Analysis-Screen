#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING="utf-8:replace"
config="${1:-configs/cardiology_three_topic.yaml}"
shift "$(( $# > 0 ? 1 : 0 ))"
args=(build --config "$config" --output-dir "${OUTPUT_DIR:-runs/qwen-001}")
if [[ -n "${NUM_PER_TOPIC:-}" ]]; then
  args+=(--num-per-topic "$NUM_PER_TOPIC")
fi
if [[ "${ADD_TOKEN_COUNTS:-1}" == 1 ]]; then
  args+=(--add-token-counts --token-batch-size "${TOKEN_BATCH_SIZE:-8}")
fi
if [[ "${RUN_RELEASE_ARTIFACTS:-${RUN_FLATTEN:-1}}" == 1 ]]; then
  args+=(--build-release-artifacts)
fi
exec "${META_SCREENING_PYTHON:-python}" -m meta_screening.cli "${args[@]}" "$@"
