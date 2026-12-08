#!/usr/bin/env bash
# LEGACY: GPU screening uses vLLM (see docs/SERVER_RUN.md). Do not use this for
# parse/classify jobs. Kept only for old local experiments.
#   bash scripts/start_ollama.sh
#   bash scripts/start_ollama.sh llama3.1:8b llama3.1:70b
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRACK_DIR="${ROOT}/outputs/ollama"
TRACK_FILE="${TRACK_DIR}/model_store_history.tsv"
TRACK_ENV_FILE="${TRACK_DIR}/model_store_current.env"
TRACK_LIST_FILE="${TRACK_DIR}/models_$(hostname -s).txt"
TRACK_RESOLVED_FILE="${TRACK_DIR}/resolved_models_$(hostname -s).tsv"

export PATH="${HOME}/.local/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/scratch/ollama/lib/ollama${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-${HOME}/scratch/ollama/models}"
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11435}"
# strict=1: fail if any requested model unavailable in Ollama registry
# strict=0: continue and let caller fallback (default)
export OLLAMA_STRICT="${OLLAMA_STRICT:-0}"

mkdir -p "$OLLAMA_MODELS" "$TRACK_DIR"
echo "[ollama] host: ${OLLAMA_HOST}"
echo "[ollama] model store: ${OLLAMA_MODELS}"

{
  printf "timestamp_utc\thost\tollama_models\thost_addr\n"
  printf "%s\t%s\t%s\t%s\n" \
    "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
    "$(hostname -s)" \
    "${OLLAMA_MODELS}" \
    "${OLLAMA_HOST}"
} > "${TRACK_ENV_FILE}.tmp"
mv "${TRACK_ENV_FILE}.tmp" "$TRACK_ENV_FILE"

if [[ ! -f "$TRACK_FILE" ]]; then
  printf "timestamp_utc\thost\tollama_models\thost_addr\n" > "$TRACK_FILE"
fi
printf "%s\t%s\t%s\t%s\n" \
  "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
  "$(hostname -s)" \
  "${OLLAMA_MODELS}" \
  "${OLLAMA_HOST}" >> "$TRACK_FILE"

if [[ ! -f "$TRACK_RESOLVED_FILE" ]]; then
  printf "timestamp_utc\thost\trequested\tresolved\tstatus\n" > "$TRACK_RESOLVED_FILE"
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama binary missing at ${HOME}/.local/bin/ollama" >&2
  exit 1
fi

if ! curl -sf "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
  nohup ollama serve > "${HOME}/scratch/ollama/ollama_${OLLAMA_HOST//[:\/]/_}.log" 2>&1 &
  echo "[ollama] starting serve pid=$! log=${HOME}/scratch/ollama/ollama_${OLLAMA_HOST//[:\/]/_}.log"
  up=0
  for _ in $(seq 1 60); do
    if curl -sf "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
      echo "[ollama] up"
      up=1
      break
    fi
    sleep 1
  done
  if [[ "$up" -ne 1 ]]; then
    echo "[ollama] serve did not come up." >&2
    exit 1
  fi
else
  echo "[ollama] already up at ${OLLAMA_HOST}"
fi

if [[ "$#" -eq 0 ]]; then
  set -- llama3.1:8b
fi

have_model() {
  local tag="$1"
  ollama show "$tag" >/dev/null 2>&1
}

model_candidates() {
  local original="$1"
  local req="${original,,}"
  case "$req" in
    llama3.1:8b|llama3.1-8b|llama-3.1-8b-instruct)
      printf "%s\n" "llama3.1:8b"
      ;;
    llama3.1:70b|llama3.1-70b|llama-3.1-70b-instruct)
      printf "%s\n" "llama3.1:70b"
      ;;
    mistral|mistral:latest|mistral-7b-instruct-v0.1)
      printf "%s\n" "mistral"
      ;;
    mixtral|mixtral:latest|mixtral-8x7b-instruct-v0.1)
      printf "%s\n" "mixtral"
      ;;
    biomistral|biomistral:latest|biomistral-7b)
      printf "%s\n" "biomistral"
      ;;
    meditron3-8b|meditron3:8b)
      printf "%s\n" "meditron3:8b" "meditron:8b"
      ;;
    meditron3-70b|meditron3:70b)
      printf "%s\n" "meditron3:70b" "meditron:70b"
      ;;
    *)
      printf "%s\n" "$original"
      ;;
  esac
}

FAILED_ANY=0

for REQUESTED_MODEL in "$@"; do
  mapfile -t CANDIDATES < <(model_candidates "$REQUESTED_MODEL")
  RESOLVED_MODEL=""

  for CAND in "${CANDIDATES[@]}"; do
    if have_model "$CAND"; then
      RESOLVED_MODEL="$CAND"
      echo "[ollama] already have ${REQUESTED_MODEL} -> ${RESOLVED_MODEL}"
      break
    fi
  done

  if [[ -z "$RESOLVED_MODEL" ]]; then
    for CAND in "${CANDIDATES[@]}"; do
      echo "[ollama] pulling ${CAND} (requested: ${REQUESTED_MODEL})"
      if ollama pull "$CAND"; then
        RESOLVED_MODEL="$CAND"
        break
      fi
      echo "[ollama] pull failed for ${CAND}, trying next candidate"
    done
  fi

  if [[ -z "$RESOLVED_MODEL" ]]; then
    echo "[ollama] failed to satisfy requested model: ${REQUESTED_MODEL}" >&2
    printf "%s\t%s\t%s\t%s\t%s\n" \
      "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
      "$(hostname -s)" \
      "${REQUESTED_MODEL}" \
      "-" \
      "failed" >> "$TRACK_RESOLVED_FILE"
    FAILED_ANY=1
    continue
  fi

  if [[ "$REQUESTED_MODEL" != "$RESOLVED_MODEL" ]] && ! have_model "$REQUESTED_MODEL"; then
    if ollama cp "$RESOLVED_MODEL" "$REQUESTED_MODEL" >/dev/null 2>&1; then
      echo "[ollama] aliased ${REQUESTED_MODEL} -> ${RESOLVED_MODEL}"
    fi
  fi

  printf "%s\t%s\t%s\t%s\t%s\n" \
    "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
    "$(hostname -s)" \
    "${REQUESTED_MODEL}" \
    "${RESOLVED_MODEL}" \
    "ok" >> "$TRACK_RESOLVED_FILE"
done

ollama list
ollama list > "$TRACK_LIST_FILE"
echo "[ollama] wrote model inventory: ${TRACK_LIST_FILE}"
echo "[ollama] wrote model-store tracker: ${TRACK_FILE}"
echo "[ollama] wrote resolution tracker: ${TRACK_RESOLVED_FILE}"

if [[ "$FAILED_ANY" -ne 0 ]]; then
  if [[ "${OLLAMA_STRICT}" == "1" ]]; then
    echo "[ollama] one or more models failed and OLLAMA_STRICT=1" >&2
    exit 1
  fi
  echo "[ollama] one or more models unavailable in Ollama; continuing for caller fallback."
fi
