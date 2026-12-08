#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CSV_PATH="data/hf/meta-screening-benchmark/validation_clean.parquet"
SPLIT_NAME="validation"
PARSE_N=500
CLASSIFY_LIMIT=0
TEMPERATURE=0.0
OUT_DIR=""
FETCH_LATEST=1
HF_ALL_SPLITS=0

PARSE_MODEL="llama3.1:8b"
CLASSIFY_MODELS_CSV="llama3.1:8b,llama3.1:70b,mistral,mixtral,biomistral,meditron3-8b,meditron3-70b"
CAND_COLS_CSV="title_abstract,screening_evidence_8k"

BACKEND="vllm" # vllm | ollama (GPU screening uses vLLM; do not use Ollama)
MISSING_BACKEND="skip" # auto | vllm | skip (legacy; only when backend=ollama)
SKIP_PARSE=0

VLLM_PORT_BASE=18000
VLLM_GPU_UTIL=0.90
VLLM_DTYPE="auto"
VLLM_START_TIMEOUT_SEC=1800
VLLM_ENGINE_READY_TIMEOUT_SEC=1800
VLLM_MAX_NUM_SEQS=64
VLLM_MAX_NUM_BATCHED_TOKENS=16384
VLLM_MAX_MODEL_LEN=0
# 0 = auto (1 for small models; all visible GPUs for 70B / Mixtral)
VLLM_TP_SIZE=0
CLASSIFY_CONCURRENCY=4
CLASSIFY_MAX_OUTPUT_TOKENS=64
PARSE_MAX_OUTPUT_TOKENS=512
CLASSIFY_BATCH_SIZE=64
MAX_CANDIDATE_TOKENS=7200
SCREEN_CONTEXT_TOKENS=8192
CONTEXT_SAFETY_TOKENS=128

while [[ $# -gt 0 ]]; do
  case "$1" in
    --csv) CSV_PATH="${2:?}"; shift 2 ;;
    --split-name) SPLIT_NAME="${2:?}"; shift 2 ;;
    --parse-n) PARSE_N="${2:?}"; shift 2 ;;
    --classify-limit) CLASSIFY_LIMIT="${2:?}"; shift 2 ;;
    --temperature) TEMPERATURE="${2:?}"; shift 2 ;;
    --parse-model) PARSE_MODEL="${2:?}"; shift 2 ;;
    --models) CLASSIFY_MODELS_CSV="${2:?}"; shift 2 ;;
    --candidate-text-cols) CAND_COLS_CSV="${2:?}"; shift 2 ;;
    --candidate-text-col) CAND_COLS_CSV="${2:?}"; shift 2 ;;
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --missing-backend) MISSING_BACKEND="${2:?}"; shift 2 ;;
    --skip-parse) SKIP_PARSE=1; shift 1 ;;
    --vllm-port-base) VLLM_PORT_BASE="${2:?}"; shift 2 ;;
    --vllm-gpu-util) VLLM_GPU_UTIL="${2:?}"; shift 2 ;;
    --vllm-dtype) VLLM_DTYPE="${2:?}"; shift 2 ;;
    --vllm-start-timeout-sec) VLLM_START_TIMEOUT_SEC="${2:?}"; shift 2 ;;
    --vllm-engine-ready-timeout-sec) VLLM_ENGINE_READY_TIMEOUT_SEC="${2:?}"; shift 2 ;;
    --vllm-max-num-seqs) VLLM_MAX_NUM_SEQS="${2:?}"; shift 2 ;;
    --vllm-max-num-batched-tokens) VLLM_MAX_NUM_BATCHED_TOKENS="${2:?}"; shift 2 ;;
    --vllm-max-model-len) VLLM_MAX_MODEL_LEN="${2:?}"; shift 2 ;;
    --vllm-tensor-parallel-size|--tensor-parallel-size) VLLM_TP_SIZE="${2:?}"; shift 2 ;;
    --classify-concurrency) CLASSIFY_CONCURRENCY="${2:?}"; shift 2 ;;
    --classify-batch-size) CLASSIFY_BATCH_SIZE="${2:?}"; shift 2 ;;
    --classify-max-output-tokens) CLASSIFY_MAX_OUTPUT_TOKENS="${2:?}"; shift 2 ;;
    --max-candidate-tokens) MAX_CANDIDATE_TOKENS="${2:?}"; shift 2 ;;
    --screen-context-tokens) SCREEN_CONTEXT_TOKENS="${2:?}"; shift 2 ;;
    --context-safety-tokens) CONTEXT_SAFETY_TOKENS="${2:?}"; shift 2 ;;
    --parse-max-output-tokens) PARSE_MAX_OUTPUT_TOKENS="${2:?}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?}"; shift 2 ;;
    --fetch-latest) FETCH_LATEST=1; shift 1 ;;
    --no-fetch-latest) FETCH_LATEST=0; shift 1 ;;
    --hf-all-splits) HF_ALL_SPLITS=1; shift 1 ;;
    -h|--help)
      cat <<'USAGE'
usage: bash scripts/run_parse_and_classify.sh [options]
  --backend MODE                vllm|ollama (default: vllm; use vllm on GPU)
  --csv PATH
  --parse-model TAG
  --models CSV
  --candidate-text-cols CSV
  --parse-n N
  --classify-limit N
  --classify-concurrency N
  --classify-batch-size N
  --skip-parse
  --missing-backend MODE        auto|vllm|skip (only for backend=ollama)
  --vllm-port-base N
  --vllm-gpu-util FLOAT
  --vllm-dtype VALUE
  --vllm-start-timeout-sec N
  --vllm-engine-ready-timeout-sec N
  --vllm-max-num-seqs N
  --vllm-max-num-batched-tokens N
  --vllm-max-model-len N
  --vllm-tensor-parallel-size N  0=auto (needed for 70B / Mixtral)
  --classify-max-output-tokens N
  --max-candidate-tokens N      Candidate evidence cap (default: 7200)
  --screen-context-tokens N     Safe shared context limit (default: 8192)
  --context-safety-tokens N     Reserved unused context (default: 128)
  --parse-max-output-tokens N
  --fetch-latest | --no-fetch-latest
  --hf-all-splits
  --out-dir PATH
USAGE
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="outputs/runs/$(date +%Y%m%d_%H%M%S)_parse_classify"
fi
mkdir -p "${OUT_DIR}"

# Prefer the active shell env (venv OR conda), then repo .venv, then legacy conda.
# activate_s1-local sets VIRTUAL_ENV; conda activate sets CONDA_PREFIX.
if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  PYTHON="${VIRTUAL_ENV}/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON="${CONDA_PREFIX}/bin/python"
elif [[ -x ".venv/bin/python" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
  PYTHON=".venv/bin/python"
elif [[ -x "/storage/home/hcoda1/9/mgalarnyk3/.conda/envs/meta-screening/bin/python" ]]; then
  PYTHON="/storage/home/hcoda1/9/mgalarnyk3/.conda/envs/meta-screening/bin/python"
else
  PYTHON="$(command -v python)"
fi
echo "[run] using python=${PYTHON} ($("${PYTHON}" -c 'import sys; print(sys.version.split()[0])'))"

# Always load .env so HF_TOKEN is available even with --no-fetch-latest.
if [[ -f ".env" ]]; then
  # shellcheck disable=SC1091
  set -a && source ".env" && set +a
fi
# Keep both token variable names populated for downstream tooling.
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

RUN_MANIFEST="${OUT_DIR}/run_manifest.env"
{
  echo "timestamp_utc=$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "host=$(hostname -s)"
  echo "cwd=${ROOT}"
  echo "python=${PYTHON}"
  echo "backend=${BACKEND}"
  echo "csv_path=${CSV_PATH}"
  echo "split_name=${SPLIT_NAME}"
  echo "parse_n=${PARSE_N}"
  echo "classify_limit=${CLASSIFY_LIMIT}"
  echo "temperature=${TEMPERATURE}"
  echo "parse_model=${PARSE_MODEL}"
  echo "classify_models_csv=${CLASSIFY_MODELS_CSV}"
  echo "candidate_text_cols_csv=${CAND_COLS_CSV}"
  echo "fetch_latest=${FETCH_LATEST}"
  echo "hf_all_splits=${HF_ALL_SPLITS}"
  echo "skip_parse=${SKIP_PARSE}"
  echo "classify_concurrency=${CLASSIFY_CONCURRENCY}"
  echo "classify_batch_size=${CLASSIFY_BATCH_SIZE}"
  echo "vllm_port_base=${VLLM_PORT_BASE}"
  echo "vllm_gpu_util=${VLLM_GPU_UTIL}"
  echo "vllm_dtype=${VLLM_DTYPE}"
  echo "vllm_start_timeout_sec=${VLLM_START_TIMEOUT_SEC}"
  echo "vllm_engine_ready_timeout_sec=${VLLM_ENGINE_READY_TIMEOUT_SEC}"
  echo "vllm_max_num_seqs=${VLLM_MAX_NUM_SEQS}"
  echo "vllm_max_num_batched_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS}"
  echo "vllm_max_model_len=${VLLM_MAX_MODEL_LEN}"
  echo "vllm_tensor_parallel_size=${VLLM_TP_SIZE}"
  echo "classify_max_output_tokens=${CLASSIFY_MAX_OUTPUT_TOKENS}"
  echo "max_candidate_tokens=${MAX_CANDIDATE_TOKENS}"
  echo "screen_context_tokens=${SCREEN_CONTEXT_TOKENS}"
  echo "context_safety_tokens=${CONTEXT_SAFETY_TOKENS}"
  echo "parse_max_output_tokens=${PARSE_MAX_OUTPUT_TOKENS}"
  echo "ollama_host=${OLLAMA_HOST:-127.0.0.1:11435}"
  echo "ollama_models_dir=${OLLAMA_MODELS:-${HOME}/scratch/ollama/models}"
} > "${RUN_MANIFEST}"

if [[ "${FETCH_LATEST}" == "1" ]]; then
  echo "[run] refreshing benchmark data from Hugging Face"
  if [[ "${HF_ALL_SPLITS}" == "1" ]]; then
    HF_FILES_CSV="validation_clean.parquet,train_clean.parquet,test_clean.parquet"
  else
    HF_FILES_CSV="$(basename "${CSV_PATH}")"
  fi
  HF_DEST_DIR="data/hf/meta-screening-benchmark"
  HF_FILES_CSV="${HF_FILES_CSV}" HF_DEST_DIR="${HF_DEST_DIR}" "${PYTHON}" - <<'PY'
import os
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, whoami

repo = "roymgabriel/meta-analysis-screen-dataset"
files = [f.strip() for f in os.environ.get("HF_FILES_CSV", "").split(",") if f.strip()]
dest = Path(os.environ.get("HF_DEST_DIR", "data/hf/meta-screening-benchmark"))
token = os.environ.get("HF_TOKEN") or None
dest.mkdir(parents=True, exist_ok=True)
if not files:
    print("No files requested for fetch.", file=sys.stderr)
    sys.exit(2)
try:
    user = whoami(token=token).get("name", "?")
except Exception as exc:
    print(f"Hugging Face auth failed: {exc}", file=sys.stderr)
    sys.exit(1)
print(f"[hf] user={user} repo={repo}")
for f in files:
    p = hf_hub_download(repo_id=repo, filename=f, repo_type="dataset", local_dir=str(dest), token=token)
    print(f"[hf] {f} -> {p}")
PY
fi

if [[ ! -f "${CSV_PATH}" ]]; then
  echo "Input split file not found: ${CSV_PATH}" >&2
  exit 1
fi

IFS=',' read -r -a CLASSIFY_MODELS <<< "${CLASSIFY_MODELS_CSV}"
IFS=',' read -r -a CAND_COLS <<< "${CAND_COLS_CSV}"
for i in "${!CLASSIFY_MODELS[@]}"; do CLASSIFY_MODELS[$i]="$(echo "${CLASSIFY_MODELS[$i]}" | xargs)"; done
for i in "${!CAND_COLS[@]}"; do CAND_COLS[$i]="$(echo "${CAND_COLS[$i]}" | xargs)"; done

echo "[run] root=${ROOT}"
echo "[run] python=${PYTHON}"
echo "[run] backend=${BACKEND}"
echo "[run] csv=${CSV_PATH}"
echo "[run] out=${OUT_DIR}"
echo "[run] parse_model=${PARSE_MODEL} parse_n=${PARSE_N}"
echo "[run] classify_models=${CLASSIFY_MODELS_CSV}"
echo "[run] candidate_text_cols=${CAND_COLS_CSV}"
echo "[run] classify_concurrency=${CLASSIFY_CONCURRENCY}"
echo "[run] classify_batch_size=${CLASSIFY_BATCH_SIZE}"
echo "[run] max_candidate_tokens=${MAX_CANDIDATE_TOKENS}"
echo "[run] screen_context_tokens=${SCREEN_CONTEXT_TOKENS}"
echo "[run] context_safety_tokens=${CONTEXT_SAFETY_TOKENS}"
echo "[run] vllm_start_timeout_sec=${VLLM_START_TIMEOUT_SEC}"
echo "[run] vllm_max_num_seqs=${VLLM_MAX_NUM_SEQS}"
echo "[run] vllm_max_num_batched_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS}"
echo "[run] vllm_max_model_len=${VLLM_MAX_MODEL_LEN}"
echo "[run] vllm_tensor_parallel_size=${VLLM_TP_SIZE} (0=auto)"
echo "[run] manifest=${RUN_MANIFEST}"

limit_args=()
if [[ "${CLASSIFY_LIMIT}" != "0" ]]; then
  limit_args=(--limit "${CLASSIFY_LIMIT}")
fi

ensure_vllm_available() {
  "${PYTHON}" - <<'PY'
import importlib.util, sys
sys.exit(0 if importlib.util.find_spec("vllm") else 1)
PY
}

detect_gpu_count() {
  local n
  n="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
  if [[ -z "${n}" || "${n}" -lt 1 ]]; then
    echo 0
  else
    echo "${n}"
  fi
}

model_needs_multi_gpu() {
  local m="${1,,}"
  case "$m" in
    *70b*|mixtral*) return 0 ;;
    *) return 1 ;;
  esac
}

# Minimum TP for large models. Prefer the smallest workable TP, not "all GPUs".
# On 4xH100, tp=4 for 70B often fails engine init; tp=2 on two 80GB cards is enough.
min_tp_for_model() {
  local m="${1,,}"
  case "$m" in
    *70b*|mixtral*) echo 2 ;;
    *) echo 1 ;;
  esac
}

resolve_tp_size() {
  local requested_model="$1"
  local n_gpu
  local need
  n_gpu="$(detect_gpu_count)"
  need="$(min_tp_for_model "${requested_model}")"
  if [[ "${VLLM_TP_SIZE}" != "0" ]]; then
    if [[ "${VLLM_TP_SIZE}" -gt "${n_gpu}" && "${n_gpu}" -gt 0 ]]; then
      echo "[run] requested TP=${VLLM_TP_SIZE} but only ${n_gpu} GPU(s) visible" >&2
      echo 0
      return
    fi
    echo "${VLLM_TP_SIZE}"
    return
  fi
  if [[ "${need}" -gt 1 ]]; then
    if [[ "${n_gpu}" -lt "${need}" ]]; then
      echo "[run] ${requested_model} needs tensor parallel >=${need}; visible=${n_gpu}" >&2
      echo 0
      return
    fi
    echo "${need}"
    return
  fi
  echo 1
}

dump_vllm_log_tail() {
  local log="$1"
  if [[ -f "${log}" ]]; then
    echo "[run] ---- first 80 lines of ${log} ----"
    head -n 80 "${log}" || true
    echo "[run] ---- error/NCCL/OOM hits in ${log} ----"
    if command -v rg >/dev/null 2>&1; then
      rg -n -i "error|exception|traceback|out of memory|nccl|cuda|permission|gated|401|403|failed" "${log}" | tail -n 50 || true
    else
      grep -n -iE "error|exception|traceback|out of memory|nccl|cuda|permission|gated|401|403|failed" "${log}" | tail -n 50 || true
    fi
    echo "[run] ---- last 40 lines of ${log} ----"
    tail -n 40 "${log}" || true
    echo "[run] ---- end log ----"
  else
    echo "[run] no vLLM log at ${log}"
  fi
}

wait_for_vllm() {
  local port="$1"
  local pid="$2"
  local tries=$(( (VLLM_START_TIMEOUT_SEC + 1) / 2 ))
  if [[ "${tries}" -lt 1 ]]; then
    tries=1
  fi
  for _ in $(seq 1 "${tries}"); do
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      echo "[run] vLLM process exited before ready (pid=${pid}, port=${port})"
      return 1
    fi
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "[run] startup timeout reached: ${VLLM_START_TIMEOUT_SEC}s (port=${port})"
  return 1
}

have_ollama_model() {
  local model="$1"
  OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11435}" ollama show "$model" >/dev/null 2>&1
}

model_to_hf_id() {
  local model="$1"
  local m="${model,,}"
  case "$m" in
    llama3.1:8b|llama-3.1-8b-instruct) echo "meta-llama/Llama-3.1-8B-Instruct" ;;
    llama3.1:70b|llama-3.1-70b-instruct) echo "meta-llama/Llama-3.1-70B-Instruct" ;;
    mistral|mistral:latest|mistral-7b-instruct-v0.1) echo "mistralai/Mistral-7B-Instruct-v0.1" ;;
    mixtral|mixtral:latest|mixtral-8x7b-instruct-v0.1) echo "mistralai/Mixtral-8x7B-Instruct-v0.1" ;;
    biomistral|biomistral:latest|biomistral-7b) echo "BioMistral/BioMistral-7B" ;;
    meditron3-8b|meditron3:8b) echo "EPFLiGHT/Meditron3-8B" ;;
    meditron3-70b|meditron3:70b) echo "EPFLiGHT/Meditron3-70B" ;;
    *) echo "" ;;
  esac
}

start_vllm_server() {
  local requested_model="$1"
  local idx="$2"
  VLLM_MODEL_HF="$(model_to_hf_id "${requested_model}")"
  if [[ -z "${VLLM_MODEL_HF}" ]]; then
    echo "[run] no HF mapping for model ${requested_model}"
    return 1
  fi
  local tp
  tp="$(resolve_tp_size "${requested_model}")"
  if [[ -z "${tp}" || "${tp}" -lt 1 ]]; then
    echo "[run] refusing to start ${requested_model}: need multi-GPU tensor parallel"
    echo "[run] check: nvidia-smi -L"
    return 1
  fi
  VLLM_PORT=$((VLLM_PORT_BASE + idx))
  VLLM_API_BASE="http://127.0.0.1:${VLLM_PORT}/v1"
  VLLM_LOG="${OUT_DIR}/vllm_${requested_model//:/-}.log"
  echo "[run] starting vLLM -> requested=${requested_model} hf=${VLLM_MODEL_HF} port=${VLLM_PORT} tp=${tp} gpus=$(detect_gpu_count)"
  local max_model_len_args=()
  local extra_args=()
  if [[ "${VLLM_MAX_MODEL_LEN}" != "0" ]]; then
    max_model_len_args=(--max-model-len "${VLLM_MAX_MODEL_LEN}")
  elif [[ "${tp}" -gt 1 ]]; then
    # Mixtral defaults to 32k context; with TP that blows KV before weights finish.
    max_model_len_args=(--max-model-len 8192)
    echo "[run] defaulting --max-model-len 8192 for tp=${tp} (override with --vllm-max-model-len)"
  fi
  if [[ "${tp}" -gt 1 ]]; then
    # Safer multi-GPU path: avoids flashinfer custom all-reduce import issues
    # (historically crashed on Python 3.10; still fine to keep on 3.12+).
    extra_args+=(--disable-custom-all-reduce)
    echo "[run] enabling --disable-custom-all-reduce for tensor-parallel=${tp}"
  fi
  # Prefer a complete local HF snapshot so gated-repo auth is not required at start.
  local model_arg="${VLLM_MODEL_HF}"
  local hf_home="${HF_HOME:-${HUGGINGFACE_HUB_CACHE:-}}"
  if [[ -z "${hf_home}" && -d "/storage/home/hcoda1/9/mgalarnyk3/r-schava6-1/hf_cache" ]]; then
    hf_home="/storage/home/hcoda1/9/mgalarnyk3/r-schava6-1/hf_cache"
  fi
  if [[ -n "${hf_home}" ]]; then
    local repo_dir="${hf_home}/hub/models--${VLLM_MODEL_HF//\//--}"
    local snap=""
    if [[ -d "${repo_dir}/snapshots" ]]; then
      snap="$(find "${repo_dir}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1 || true)"
    fi
    if [[ -n "${snap}" && -f "${snap}/config.json" ]]; then
      model_arg="${snap}"
      echo "[run] using local HF snapshot: ${model_arg}"
    fi
  fi
  VLLM_TOKENIZER_SOURCE="${model_arg}"

  # spawn avoids fork+CUDA issues that often show up as empty "Failed core proc(s): {}"
  export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
  local -a run_env=(
    "VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_SEC}"
    "VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD}"
  )
  # Non-interactive bash does not load ~/.bashrc; pass HF auth/cache into the vLLM child.
  if [[ -n "${hf_home}" ]]; then
    run_env+=("HF_HOME=${hf_home}")
    run_env+=("HUGGINGFACE_HUB_CACHE=${hf_home}/hub")
  fi
  if [[ -n "${HF_TOKEN:-}" ]]; then
    run_env+=("HF_TOKEN=${HF_TOKEN}")
    run_env+=("HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}")
  elif [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    run_env+=("HF_TOKEN=${HUGGING_FACE_HUB_TOKEN}")
    run_env+=("HUGGING_FACE_HUB_TOKEN=${HUGGING_FACE_HUB_TOKEN}")
  elif [[ -n "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
    run_env+=("HF_TOKEN=${HUGGINGFACE_HUB_TOKEN}")
    run_env+=("HUGGING_FACE_HUB_TOKEN=${HUGGINGFACE_HUB_TOKEN}")
  fi
  if [[ "${tp}" -gt 1 ]]; then
    local cuda_visible
    cuda_visible="$(seq -s, 0 $((tp - 1)))"
    run_env+=("CUDA_VISIBLE_DEVICES=${cuda_visible}")
    echo "[run] pinning CUDA_VISIBLE_DEVICES=${cuda_visible} for tp=${tp}"
  fi
  echo "[run] VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD}"
  local -a served_name_args=()
  if [[ "${model_arg}" != "${VLLM_MODEL_HF}" ]]; then
    served_name_args=(--served-model-name "${VLLM_MODEL_HF}")
  fi
  env "${run_env[@]}" \
  "${PYTHON}" -m vllm.entrypoints.openai.api_server \
    --model "${model_arg}" \
    "${served_name_args[@]}" \
    --port "${VLLM_PORT}" \
    --dtype "${VLLM_DTYPE}" \
    --gpu-memory-utilization "${VLLM_GPU_UTIL}" \
    --tensor-parallel-size "${tp}" \
    --distributed-executor-backend mp \
    --max-num-seqs "${VLLM_MAX_NUM_SEQS}" \
    --max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}" \
    "${max_model_len_args[@]}" \
    "${extra_args[@]}" \
    > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
  if ! wait_for_vllm "${VLLM_PORT}" "${VLLM_PID}"; then
    echo "[run] vLLM failed to start for ${requested_model}. See ${VLLM_LOG}"
    dump_vllm_log_tail "${VLLM_LOG}"
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    wait "${VLLM_PID}" >/dev/null 2>&1 || true
    return 1
  fi
  return 0
}

stop_vllm_server() {
  if [[ -n "${VLLM_PID:-}" ]]; then
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    wait "${VLLM_PID}" >/dev/null 2>&1 || true
  fi
}

run_parse_ollama() {
  local parse_tag="${PARSE_MODEL//:/-}"
  "${PYTHON}" scripts/validate_parse_quality.py \
    --csv "${CSV_PATH}" \
    --n "${PARSE_N}" \
    --model "${PARSE_MODEL}" \
    --temperature "${TEMPERATURE}" \
    --out "${OUT_DIR}/parse_${parse_tag}.jsonl"
}

run_parse_vllm() {
  local parse_tag="${PARSE_MODEL//:/-}"
  "${PYTHON}" scripts/validate_parse_quality_openai_compat.py \
    --csv "${CSV_PATH}" \
    --n "${PARSE_N}" \
    --model "${VLLM_MODEL_HF}" \
    --api-base "${VLLM_API_BASE}" \
    --temperature "${TEMPERATURE}" \
    --max-output-tokens "${PARSE_MAX_OUTPUT_TOKENS}" \
    --out "${OUT_DIR}/parse_${parse_tag}.jsonl"
}

run_classification_ollama_for_model() {
  local model="$1"
  local tag="${model//:/-}"
  for cand_col in "${CAND_COLS[@]}"; do
    [[ -z "${cand_col}" ]] && continue
    echo "[run] classification -> backend=ollama model=${model} col=${cand_col}"
    "${PYTHON}" scripts/screen_llama31_8b.py \
      --split-csv "${CSV_PATH}" \
      --split-name "${SPLIT_NAME}" \
      --candidate-text-col "${cand_col}" \
      --model "${model}" \
      --concurrency "${CLASSIFY_CONCURRENCY}" \
      --temperature "${TEMPERATURE}" \
      --out "${OUT_DIR}/screen_${tag}_${SPLIT_NAME}_${cand_col}.csv" \
      "${limit_args[@]}"
  done
}

run_classification_vllm_for_model() {
  local requested_model="$1"
  local tag="${requested_model//:/-}"
  for cand_col in "${CAND_COLS[@]}"; do
    [[ -z "${cand_col}" ]] && continue
    echo "[run] classification -> backend=vllm model=${requested_model} hf=${VLLM_MODEL_HF} col=${cand_col}"
    # Prefer /v1/chat/completions/batch; screener auto-falls back if the
    # server lacks that route (older vLLM like 0.15).
    "${PYTHON}" scripts/screen_openai_compat.py \
      --split-csv "${CSV_PATH}" \
      --split-name "${SPLIT_NAME}" \
      --candidate-text-col "${cand_col}" \
      --model "${VLLM_MODEL_HF}" \
      --tokenizer "${VLLM_TOKENIZER_SOURCE:-${VLLM_MODEL_HF}}" \
      --api-base "${VLLM_API_BASE}" \
      --concurrency "${CLASSIFY_CONCURRENCY}" \
      --use-batch-endpoint \
      --batch-size "${CLASSIFY_BATCH_SIZE}" \
      --temperature "${TEMPERATURE}" \
      --max-output-tokens "${CLASSIFY_MAX_OUTPUT_TOKENS}" \
      --max-candidate-tokens "${MAX_CANDIDATE_TOKENS}" \
      --max-context-tokens "${SCREEN_CONTEXT_TOKENS}" \
      --context-safety-tokens "${CONTEXT_SAFETY_TOKENS}" \
      --out "${OUT_DIR}/screen_${tag}_${SPLIT_NAME}_${cand_col}.csv" \
      "${limit_args[@]}"
  done
}

if [[ "${BACKEND}" == "vllm" ]]; then
  if ! ensure_vllm_available; then
    echo "vLLM is not installed in ${PYTHON}. Install first: ${PYTHON} -m pip install vllm" >&2
    exit 1
  fi
else
  ALL_MODELS=("${PARSE_MODEL}")
  for m in "${CLASSIFY_MODELS[@]}"; do
    seen=0
    for x in "${ALL_MODELS[@]}"; do [[ "$x" == "$m" ]] && seen=1 && break; done
    [[ "${seen}" -eq 0 ]] && ALL_MODELS+=("$m")
  done
  echo "[run] ensuring ollama + models: ${ALL_MODELS[*]}"
  bash scripts/setup_models.sh "${ALL_MODELS[@]}"
fi

if [[ "${SKIP_PARSE}" == "1" ]]; then
  echo "[run] parse step skipped (--skip-parse)"
else
  if [[ "${BACKEND}" == "vllm" ]]; then
    if start_vllm_server "${PARSE_MODEL}" 0; then
      run_parse_vllm
      stop_vllm_server
    else
      exit 1
    fi
  else
    echo "[run] parse check -> ${PARSE_MODEL}"
    run_parse_ollama
  fi
fi

if [[ "${BACKEND}" == "vllm" ]]; then
  model_idx=1
  for model in "${CLASSIFY_MODELS[@]}"; do
    [[ -z "${model}" ]] && continue
    if start_vllm_server "${model}" "${model_idx}"; then
      run_classification_vllm_for_model "${model}"
      stop_vllm_server
    else
      echo "[run] skipping model (no vLLM mapping/start failure): ${model}"
    fi
    model_idx=$((model_idx + 1))
  done
else
  model_idx=1
  for model in "${CLASSIFY_MODELS[@]}"; do
    [[ -z "${model}" ]] && continue
    if have_ollama_model "${model}"; then
      run_classification_ollama_for_model "${model}"
      continue
    fi
    case "${MISSING_BACKEND}" in
      skip)
        echo "[run] model not on Ollama, skipping: ${model}"
        ;;
      auto|vllm)
        if ! ensure_vllm_available; then
          echo "[run] vLLM unavailable; skipping missing model: ${model}"
          continue
        fi
        if start_vllm_server "${model}" "${model_idx}"; then
          run_classification_vllm_for_model "${model}"
          stop_vllm_server
        else
          echo "[run] fallback start failed; skipping model: ${model}"
        fi
        ;;
      *)
        echo "[run] unknown --missing-backend=${MISSING_BACKEND}; skipping ${model}"
        ;;
    esac
    model_idx=$((model_idx + 1))
  done
fi

echo "[run] done"
echo "[run] outputs:"
ls -lh "${OUT_DIR}"
