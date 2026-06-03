#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${LOG_DIR:-/data/logs}" "${LOG_ARCHIVE_DIR:-/data/logs/archive}" "${JOURNAL_ARCHIVE_DIR:-/data/logs/archive}" "${MODEL_DIR:-/data/models}"

if [ ! -f "${MODEL_DIR:-/data/models}/rl_qtable.json" ] && [ -f "/app/models/rl_qtable.json" ]; then
  cp /app/models/rl_qtable.json "${MODEL_DIR:-/data/models}/rl_qtable.json"
fi

exec python /app/multi_agent_orchestrator.py
