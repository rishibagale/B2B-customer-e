#!/usr/bin/env bash
set -euo pipefail

echo "[start_combined] Running database migrations..."
alembic upgrade head

echo "[start_combined] Seeding demo tenants (idempotent if-empty)..."
python -m cli.main seed-demo --if-empty

PIDS=()

cleanup() {
  local sig_exit="${1:-0}"
  set +e
  echo "[start_combined] Stopping child processes..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "$sig_exit"
}

trap 'cleanup 0' SIGTERM SIGINT

export CRM_MCP_URL="${CRM_MCP_URL:-http://127.0.0.1:8001/mcp}"
export GITHUB_SLACK_MCP_URL="${GITHUB_SLACK_MCP_URL:-http://127.0.0.1:8002/mcp}"

echo "[start_combined] Starting CRM Postgres MCP server on 127.0.0.1:8001..."
uvicorn mcp_servers.crm_postgres_mcp:app --host 127.0.0.1 --port 8001 &
PIDS+=($!)

echo "[start_combined] Starting GitHub/Slack MCP server on 127.0.0.1:8002..."
uvicorn mcp_servers.github_slack_mcp:app --host 127.0.0.1 --port 8002 &
PIDS+=($!)

echo "[start_combined] Waiting for MCP servers on 127.0.0.1:8001 and 127.0.0.1:8002..."
python - <<'PY'
import sys, time, urllib.request
deadline = time.monotonic() + 20.0
urls = ("http://127.0.0.1:8001/healthz", "http://127.0.0.1:8002/healthz")
pending = set(urls)
while pending and time.monotonic() < deadline:
    for url in list(pending):
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    pending.discard(url)
        except Exception:
            pass
    if pending:
        time.sleep(0.25)
if pending:
    print(f"[start_combined] MCP readiness timeout: {sorted(pending)}", file=sys.stderr)
    sys.exit(1)
PY

echo "[start_combined] Starting arq background worker..."
arq worker.main.WorkerSettings &
PIDS+=($!)

echo "[start_combined] Starting FastAPI web service on 0.0.0.0:${PORT:-8000}..."
uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}" &
API_PID=$!
PIDS+=("$API_PID")

set +e
wait -n "${PIDS[@]}"
exit_code=$?
set -e

echo "[start_combined] Child process exited with status ${exit_code}; cleaning up."
cleanup "$exit_code"
