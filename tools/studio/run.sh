#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
UVICORN="$ROOT/.venv/bin/uvicorn"
[[ -x "$UVICORN" ]] || UVICORN="uvicorn"

BACKEND_PID=""
BUN_PID=""

cleanup() {
  echo ""
  echo "[studio] Shutting down..."
  [[ -n "$BUN_PID" ]] && kill "$BUN_PID" 2>/dev/null || true
  [[ -n "$BACKEND_PID" ]] && kill "$BACKEND_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[studio] Starting Python inference backend on http://127.0.0.1:18765 ..."
"$UVICORN" backend:app --app-dir "$DIR" --host 127.0.0.1 --port 18765 --log-level warning &
BACKEND_PID=$!

echo "[studio] Waiting for models to load & warm up..."
for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:18765/health | grep -q '"ready":true'; then
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[studio] Backend exited unexpectedly."
    exit 1
  fi
  sleep 1
done

echo "[studio] Starting Bun + HTMX server on http://127.0.0.1:3000 ..."
bun run "$DIR/server.ts" &
BUN_PID=$!

echo "[studio] Ready! Open http://127.0.0.1:3000"
wait
