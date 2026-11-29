#!/usr/bin/env bash
# Start RAG Workbench: services (Docker) -> database migrations -> backend API -> frontend UI.
# Ctrl+C stops the API and the UI (the Docker services keep running).
#
# Usage:
#   ./run.sh                 start everything
#   ./run.sh --reload        backend restarts itself when code changes
#   ./run.sh --no-services   don't touch Docker (services already running)
#
# Settings (environment variables):
#   CONDA_ENV=rag   API_PORT=8000   UI_PORT=8501
#   Backend settings (LLM, retrieval, ...) come from backend/.env (see backend/.env.example).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${CONDA_ENV:-rag}"
API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-8501}"
RELOAD=""
START_SERVICES=1

for arg in "$@"; do
  case "$arg" in
    --reload) RELOAD="--reload --reload-dir $ROOT/backend/src" ;;
    --no-services) START_SERVICES=0 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (see ./run.sh --help)"; exit 1 ;;
  esac
done

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

wait_healthy() {  # container, seconds
  local name="$1" timeout="$2" status=""
  for _ in $(seq "$timeout"); do
    status="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$name" 2>/dev/null || true)"
    [[ "$status" == "healthy" || "$status" == "running" ]] && return 0
    sleep 1
  done
  fail "$name did not become ready (status: ${status:-missing})"
}

# ---------- python environment ----------
if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
  command -v conda >/dev/null || fail "conda not found; activate your Python environment first"
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV" || fail "conda environment '$CONDA_ENV' not found (set CONDA_ENV=...)"
fi
python -c "import fastapi, streamlit" 2>/dev/null \
  || fail "missing packages: pip install -r backend/requirements.txt -r frontend/requirements.txt"

# ---------- ports ----------
port_busy "$API_PORT" && fail "port $API_PORT is in use (another API?). Stop it: pkill -f 'uvicorn rag_workbench.api.main:app' or use API_PORT=..."
port_busy "$UI_PORT" && fail "port $UI_PORT is in use (another UI?). Stop it: pkill -f 'streamlit run' or use UI_PORT=..."

# ---------- services ----------
if [[ "$START_SERVICES" == 1 ]]; then
  say "Starting services (postgres, qdrant, minio, redis)"
  (cd "$ROOT" && docker compose up -d postgres qdrant minio redis)
  for c in postgres qdrant minio redis; do wait_healthy "rag-workbench-$c-1" 60; done
fi

[[ -f "$ROOT/backend/.env" ]] || say "No backend/.env: using defaults (LLM = gpt-oss on the shared server). Copy backend/.env.example to change."

# ---------- database ----------
say "Updating the database (alembic upgrade head)"
(cd "$ROOT/backend" && PYTHONPATH=src alembic upgrade head)

# ---------- start API + UI ----------
PIDS=()
cleanup() {
  trap - INT TERM EXIT
  [[ ${#PIDS[@]} -gt 0 ]] || return 0
  say "Stopping API and UI"
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

# Each runs in its own process group (setsid), so stopping kills the whole pipeline;
# output is prefixed with [api] / [ui].
say "Starting backend API on http://localhost:$API_PORT"
setsid bash -c "cd '$ROOT/backend' && exec uvicorn rag_workbench.api.main:app --app-dir src --host 127.0.0.1 --port $API_PORT $RELOAD 2>&1 | sed -u 's/^/[api] /'" &
PIDS+=($!)

for _ in $(seq 120); do
  curl -sf "http://localhost:$API_PORT/health" >/dev/null && break
  kill -0 "${PIDS[0]}" 2>/dev/null || fail "the API stopped while starting (see [api] lines above)"
  sleep 1
done
curl -sf "http://localhost:$API_PORT/health" >/dev/null || fail "the API did not answer on port $API_PORT"
say "API health: $(curl -s "http://localhost:$API_PORT/health")"

say "Starting frontend UI on http://localhost:$UI_PORT"
setsid bash -c "cd '$ROOT/frontend' && RAG_API_URL='http://localhost:$API_PORT' exec streamlit run app.py --server.port $UI_PORT --server.headless true --browser.gatherUsageStats false 2>&1 | sed -u 's/^/[ui]  /'" &
PIDS+=($!)

say "Ready:  UI http://localhost:$UI_PORT   ·   API docs http://localhost:$API_PORT/docs   ·   Ctrl+C to stop"
wait -n "${PIDS[@]}" || true
say "One of the processes stopped"
