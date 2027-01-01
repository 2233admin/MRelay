#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"
TEMPLATE="${TEMPLATE:-bodice_shirt}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x "/venv/bin/python3" && -z "${VIRTUAL_ENV:-}" ]]; then
  PYTHON_BIN="/venv/bin/python3"
fi

echo "Starting MRelay Garment Core v0.3.5 Studio at http://${HOST}:${PORT} (template=${TEMPLATE})"
exec env PYTHONPATH="${ROOT}/python:${PYTHONPATH:-}" \
  "${PYTHON_BIN}" -m mrelay_garment.server.app \
  --host "${HOST}" \
  --port "${PORT}" \
  --template "${TEMPLATE}" \
  "$@"
