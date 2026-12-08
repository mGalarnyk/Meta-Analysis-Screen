#!/usr/bin/env bash
# User-launched production workflow; no publication or remote writes.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
mode="${1:-build}"
run_dir="${2:-runs/qwen-001}"
config="configs/cardiology_three_topic.yaml"
python_bin="${META_SCREENING_PYTHON:-$repo/.venv/bin/python}"
if [[ $# -gt 3 || ( "$mode" != build && "$mode" != resume ) ]]; then
  echo "Usage: bash scripts/run_v2_full.sh [build|resume] [run-directory] [targets-per-topic]" >&2
  exit 2
fi
cap_args=()
if [[ $# -eq 3 ]]; then
  if [[ ! "$3" =~ ^[1-9][0-9]*$ ]]; then
    echo "targets-per-topic must be a positive integer." >&2
    exit 2
  fi
  cap_args=(--num-per-topic "$3")
fi
if [[ "$mode" == build && ( -e "$run_dir/raw.csv" || -e "$run_dir/splits" ) ]]; then
  echo "[error] Existing run: use resume or choose a fresh directory." >&2
  exit 2
fi
if [[ "$mode" == resume && ! -f "$run_dir/splits/checkpoint/progress.jsonl" ]]; then
  echo "[error] No checkpoint found; use build for a fresh run." >&2
  exit 2
fi
# Offline, mocked-provider tests. No Ollama generation or paid API calls.
"$python_bin" -m pytest -q
mkdir -p "$run_dir"
if [[ "$mode" == resume && -f "$run_dir/splits/build_report.json" && -f "$run_dir/splits/finalize_dataset_report.json" && -f "$run_dir/splits/truncation_report.json" ]]; then
  "$python_bin" scripts/finalize_demo.py --run "$run_dir" 2>&1 | tee -a "$run_dir/build.log"
  exit 0
fi
"$python_bin" -m meta_screening.cli doctor --config "$config" --out "$run_dir/doctor_report.json"
"$python_bin" -m meta_screening.cli "$mode" --config "$config" \
  --output-dir "$run_dir" \
  --add-token-counts --token-batch-size 8 \
  "${cap_args[@]}" \
  2>&1 | tee -a "$run_dir/build.log"
"$python_bin" scripts/finalize_demo.py --run "$run_dir" 2>&1 | tee -a "$run_dir/build.log"
