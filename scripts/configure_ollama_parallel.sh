#!/usr/bin/env bash
# Run this yourself after the smoke finishes; it restarts the selected server.
set -euo pipefail
service="${1:-ollama.service}"
parallel="${META_SCREENING_PARALLEL:-4}"
if [[ "$parallel" != 4 && "$parallel" != 8 ]]; then
  echo "[error] META_SCREENING_PARALLEL must be 4 or 8." >&2
  exit 2
fi
if [[ $# -eq 0 && "$(systemctl show ollama.service --property=LoadState --value 2>/dev/null)" != loaded && "$(systemctl show snap.ollama.listener.service --property=LoadState --value 2>/dev/null)" == loaded ]]; then
  service=snap.ollama.listener.service
fi
if [[ "$service" != ollama.service && ! "$service" =~ ^snap\.ollama\.[A-Za-z0-9_-]+\.service$ ]]; then
  echo "[error] Pass ollama.service or the exact snap.ollama.<name>.service unit." >&2
  exit 2
fi
if [[ "$(systemctl show "$service" --property=LoadState --value 2>/dev/null)" != loaded ]]; then
  echo "[error] $service is not installed. Locate the Ollama service with:" >&2
  echo "  systemctl list-units --all '*ollama*'" >&2
  echo "Then rerun this script with its exact service name." >&2
  echo "For a manually launched server, set OLLAMA_NUM_PARALLEL=$parallel OLLAMA_KEEP_ALIVE=30m in its launcher and restart it." >&2
  exit 2
fi
sudo mkdir -p "/etc/systemd/system/$service.d"
sudo tee "/etc/systemd/system/$service.d/99-meta-screening-parallel.conf" >/dev/null <<CONF
[Service]
Environment="OLLAMA_NUM_PARALLEL=$parallel"
Environment="OLLAMA_KEEP_ALIVE=30m"
CONF
sudo systemctl daemon-reload
sudo systemctl restart "$service"
systemctl is-active "$service"
echo "Configured $parallel parallel requests and 30-minute model residency. No model/context/quantization changes."
if [[ "$service" != ollama.service ]]; then
  echo "Before generation: export META_SCREENING_OLLAMA_SERVICE=$service"
fi

# Type=simple services can be active before their HTTP listener is ready.
echo "Waiting for Ollama API readiness (up to 120 seconds)..."
deadline=$((SECONDS + 120))
ready=false
while (( SECONDS < deadline )); do
  if curl --fail --silent --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
    ready=true
    break
  fi
  if systemctl is-failed --quiet "$service"; then
    echo "[error] $service failed during startup." >&2
    break
  fi
  sleep 2
done
if [[ "$ready" != true ]]; then
  echo "[error] Ollama API did not become ready; generation has not started." >&2
  echo "Inspect: sudo journalctl -u $service -n 50 --no-pager" >&2
  exit 2
fi
echo "Ollama API is ready; loading Qwen."

# Load the existing model only; send no research prompt or sample text.
curl --fail --silent --show-error --max-time 180 \
  http://127.0.0.1:11434/api/generate \
  -H 'Content-Type: application/json' \
  --data '{"model":"qwen2.5:14b","stream":false,"keep_alive":"30m","options":{"num_ctx":8192}}' >/dev/null
model_status="$(ollama ps)"
printf '%s\n' "$model_status"
if ! awk '$1 == "qwen2.5:14b" && /100% GPU/ { found=1 } END { exit !found }' <<< "$model_status"; then
  echo "[error] Qwen is not reporting 100% GPU; full generation has not started." >&2
  exit 2
fi
