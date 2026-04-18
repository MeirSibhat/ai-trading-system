#!/usr/bin/env bash
# Setup: install all Python service dependencies locally
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

SERVICES=(
  "services/data-service"
  "services/orchestrator"
  "services/agents/technical-agent"
  "services/agents/news-agent"
  "services/agents/risk-agent"
  "services/backtest-service"
  "services/portfolio-service"
)

if ! command -v python3 &>/dev/null; then
  echo "ERROR: python3 not found. Please install Python 3.9+." >&2
  exit 1
fi

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "==> Using Python $PYTHON_VERSION"

echo "==> Setting up Python virtual environments..."

for svc in "${SERVICES[@]}"; do
  path="$ROOT/$svc"
  echo "--> $svc"
  cd "$path"
  python3 -m venv venv
  venv/bin/pip install --upgrade pip --quiet
  if ! venv/bin/pip install -r requirements.txt; then
    echo "ERROR: pip install failed for $svc" >&2
    exit 1
  fi
  cd "$ROOT"
done

echo ""
echo "==> Setup complete!"
echo "    Run './scripts/start-all.sh' to start all services."
