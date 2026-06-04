#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/app}"
PYTHON_CMD="${PYTHON_CMD:-python}"

mkdir -p "${LOG_DIR:-/data/logs}" "${LOG_ARCHIVE_DIR:-/data/logs/archive}" "${JOURNAL_ARCHIVE_DIR:-/data/logs/archive}" "${MODEL_DIR:-/data/models}"

if [ ! -f "${MODEL_DIR:-/data/models}/rl_qtable.json" ] && [ -f "$APP_DIR/models/rl_qtable.json" ]; then
  cp "$APP_DIR/models/rl_qtable.json" "${MODEL_DIR:-/data/models}/rl_qtable.json"
fi

cleanup() {
  if [ -n "${TELEGRAM_STATUS_BOT_PID:-}" ] && kill -0 "$TELEGRAM_STATUS_BOT_PID" 2>/dev/null; then
    kill "$TELEGRAM_STATUS_BOT_PID" 2>/dev/null || true
    wait "$TELEGRAM_STATUS_BOT_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

$PYTHON_CMD "$APP_DIR/telegram_status_bot.py" &
TELEGRAM_STATUS_BOT_PID=$!

$PYTHON_CMD "$APP_DIR/multi_agent_orchestrator.py" &
ORCHESTRATOR_PID=$!

if wait "$ORCHESTRATOR_PID"; then
  ORCHESTRATOR_STATUS=0
else
  ORCHESTRATOR_STATUS=$?
fi

exit "$ORCHESTRATOR_STATUS"
