#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="/storage/home/hcoda1/9/mgalarnyk3/r-schava6-1/.venv/s1-local"

cd "$REPO_ROOT"
source "$VENV_PATH/bin/activate"

if [[ ! -f .env ]]; then
  echo "Missing $REPO_ROOT/.env" >&2
  exit 1
fi

set -a
source .env
set +a

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set in $REPO_ROOT/.env" >&2
  exit 1
fi

export HF_TOKEN
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export HF_HOME="/storage/home/hcoda1/9/mgalarnyk3/r-schava6-1/hf_cache"
export VLLM_ATTENTION_BACKEND="FLASHINFER"

python -m pip install -e '.[flyte]'

flyte run --local workflows/screening_flyte2_pace.py screen_all_models_pace \
  --dataset data/hf/meta-screening-benchmark/validation_clean.parquet \
  --split_name validation \
  --models llama3.1:8b,llama3.1:70b \
  --candidate_text_cols title_abstract,screening_evidence_2k,screening_evidence_4k,screening_evidence_8k \
  --out_dir runs/prompt_v4_llama_excerpt_logprobs
