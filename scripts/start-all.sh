#!/usr/bin/env bash
# Start all Python services locally (without Docker)
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIDS=()

# Load .env if exists (safe method – handles spaces and special chars)
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ROOT/.env"
  set +a
fi

cleanup() {
  echo ""
  echo "==> Stopping all services..."
  for pid in "${PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  # Give processes 5 seconds to exit gracefully, then force kill
  sleep 5
  for pid in "${PIDS[@]}"; do
    kill -KILL "$pid" 2>/dev/null || true
  done
  exit 0
}
trap cleanup INT TERM

start_service() {
  local name=$1
  local path=$2
  local port=$3
  local extra_env=$4

  echo "--> Starting $name on port $port"
  cd "$ROOT/$path"
  env $extra_env venv/bin/uvicorn main:app --host 0.0.0.0 --port "$port" --reload &
  PIDS+=($!)
  cd "$ROOT"
}

# ── ensure MongoDB is running ──────────────────────────────────────────────────
if ! curl -s --max-time 2 http://localhost:27017 > /dev/null 2>&1; then
  echo "--> MongoDB not detected on :27017 — attempting to start..."
  if command -v brew &>/dev/null && brew services list | grep -q mongodb; then
    brew services start mongodb-community 2>/dev/null || brew services start mongodb 2>/dev/null || true
    sleep 3
  elif command -v mongod &>/dev/null; then
    mkdir -p /tmp/mongodb-data
    mongod --dbpath /tmp/mongodb-data --fork --logpath /tmp/mongod.log --quiet
    sleep 2
  else
    echo "WARNING: MongoDB not found. Install with: brew install mongodb-community"
    echo "         or run: docker run -d -p 27017:27017 mongo:7"
  fi
else
  echo "--> MongoDB already running on :27017"
fi

start_service "data-service"       "services/data-service"              8001 \
  "ALPHA_VANTAGE_API_KEY=${ALPHA_VANTAGE_API_KEY} FINNHUB_API_KEY=${FINNHUB_API_KEY}"
start_service "technical-agent"    "services/agents/technical-agent"    8002
start_service "news-agent"         "services/agents/news-agent"         8003 \
  "FINNHUB_API_KEY=${FINNHUB_API_KEY}"
start_service "risk-agent"         "services/agents/risk-agent"         8004
start_service "backtest-service"   "services/backtest-service"          8005
start_service "orchestrator"       "services/orchestrator"              8000 \
  "DATA_SERVICE_URL=http://localhost:8001 TECHNICAL_AGENT_URL=http://localhost:8002 NEWS_AGENT_URL=http://localhost:8003 RISK_AGENT_URL=http://localhost:8004 BACKTEST_SERVICE_URL=http://localhost:8005"
start_service "portfolio-service"  "services/portfolio-service"         8006 \
  "MONGO_URI=mongodb://localhost:27017 DB_NAME=trading_portfolio DATA_SERVICE_URL=http://localhost:8001 ORCHESTRATOR_URL=http://localhost:8000 NEWS_AGENT_URL=http://localhost:8003"

echo ""
echo "==> All 7 services started!"
echo "    Orchestrator:        http://localhost:8000"
echo "    Data Service:        http://localhost:8001"
echo "    Backtest Service:    http://localhost:8005"
echo "    Portfolio Service:   http://localhost:8006"
echo "    API Docs:            http://localhost:8000/docs"
echo "    Portfolio API Docs:  http://localhost:8006/docs"
echo ""
echo "    Press Ctrl+C to stop all."

wait
