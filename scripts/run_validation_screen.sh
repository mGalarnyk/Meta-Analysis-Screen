#!/usr/bin/env bash
# One shot: official validation split + Llama 3.1 8B and 70B screening via vLLM.
#
#   bash scripts/run_validation_screen.sh
#   bash scripts/run_validation_screen.sh --limit 102
#
# Must be a GPU node. Downloads:
#   data/hf/meta-screening-benchmark/validation_clean.parquet
# Then screens the validation split with title+abstract for each model.
# Do not use Ollama for this path.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LIMIT=0
CAND_COL="title_abstract"
SPLIT="$ROOT/data/hf/meta-screening-benchmark/validation_clean.parquet"
MODELS_CSV="llama3.1:8b,llama3.1:70b"
OUT_DIR="$ROOT/outputs/screening/validation_vllm"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit)
      LIMIT="${2:?--limit needs a number}"
      shift 2
      ;;
    --candidate-text-col)
      CAND_COL="${2:?}"
      shift 2
      ;;
    --split)
      SPLIT="${2:?}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:?}"
      shift 2
      ;;
    -h|--help)
      echo "usage: bash scripts/run_validation_screen.sh [--limit N] [--candidate-text-col title_abstract]"
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      echo "usage: bash scripts/run_validation_screen.sh [--limit N]" >&2
      exit 2
      ;;
  esac
done

export PATH="${HOME}/.local/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -x .venv/bin/python ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
  PYTHON=".venv/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON="${CONDA_PREFIX}/bin/python"
elif [[ -x "${HOME}/.conda/envs/meta-screening/bin/python" ]]; then
  PYTHON="${HOME}/.conda/envs/meta-screening/bin/python"
else
  PYTHON="$(command -v python)"
fi

echo "[val] host=$(hostname)"
echo "[val] python=${PYTHON}"
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null; then
  echo "[val] no GPU. Run this on the compute node, not a login node." >&2
  exit 1
fi
nvidia-smi -L | head -5

if ! "${PYTHON}" -c "import vllm" >/dev/null 2>&1; then
  echo "[val] vLLM missing in ${PYTHON}. Install: ${PYTHON} -m pip install vllm" >&2
  exit 1
fi

echo "[val] 1/2 download validation_clean.parquet"
"$PYTHON" scripts/fetch_benchmark.py
if [[ ! -f "$SPLIT" ]]; then
  echo "[val] missing ${SPLIT}" >&2
  exit 1
fi

echo "[val] 2/2 screen via vLLM (models=${MODELS_CSV}, col=${CAND_COL}, limit=${LIMIT})"
bash scripts/run_parse_and_classify.sh \
  --backend vllm \
  --skip-parse \
  --csv "$SPLIT" \
  --split-name validation \
  --models "$MODELS_CSV" \
  --candidate-text-cols "$CAND_COL" \
  --classify-limit "$LIMIT" \
  --classify-concurrency 8 \
  --classify-batch-size 64 \
  --out-dir "$OUT_DIR" \
  --no-fetch-latest

echo "[val] done"
ls -lh "${OUT_DIR}"/screen_*.csv 2>/dev/null || true
