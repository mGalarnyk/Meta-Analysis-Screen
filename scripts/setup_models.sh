#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Wrapper for model setup + tracking.
# If no args provided, defaults are handled by start_ollama.sh.
bash scripts/start_ollama.sh "$@"
