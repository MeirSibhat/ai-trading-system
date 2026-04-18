# AI Trading System – V2

Multi-agent AI trading decision engine with portfolio management, paper trading, and prediction accuracy tracking.

## Architecture

```
ai-trading-system/
├── services/
│   ├── orchestrator/          (port 8000) – Decision engine (weighs all agent signals)
│   ├── data-service/          (port 8001) – Live market data via yfinance + Alpha Vantage
│   ├── backtest-service/      (port 8005) – Walk-forward backtesting engine
│   ├── portfolio-service/     (port 8006) – Portfolio tracking, paper trading, scan scheduler
│   └── agents/
│       ├── technical-agent/   (port 8002) – RSI, MACD, Bollinger Bands, StochRSI, ATR
│       ├── news-agent/        (port 8003) – VADER NLP sentiment analysis
│       └── risk-agent/        (port 8004) – Volatility, drawdown, risk scoring
├── frontend/
│   └── react-app/             (port 3000) – React 18 + TypeScript dashboard
├── scripts/
│   ├── setup.sh               – Install all Python venvs + npm dependencies
│   └── start-all.sh           – Start all services manually (dev mode)
└── docker-compose.yml
```

## Service Ports

| Service            | Port | Docs                              |
|--------------------|------|-----------------------------------|
| Orchestrator       | 8000 | http://localhost:8000/docs        |
| Data Service       | 8001 | http://localhost:8001/docs        |
| Technical Agent    | 8002 | http://localhost:8002/docs        |
| News Agent         | 8003 | http://localhost:8003/docs        |
| Risk Agent         | 8004 | http://localhost:8004/docs        |
| Backtest Service   | 8005 | http://localhost:8005/docs        |
| Portfolio Service  | 8006 | http://localhost:8006/docs        |
| Frontend           | 3000 | http://localhost:3000             |
| MongoDB            | 27017| (background service via Homebrew) |

## Running Automatically (macOS LaunchAgents)

All services are configured to **start automatically** when you log into your Mac and **restart automatically** if they crash.

### One-time setup (already done)
```bash
# All LaunchAgents are installed at:
ls ~/Library/LaunchAgents/com.meir.*.plist
```

### Manage individual services
```bash
# Stop a service
launchctl unload ~/Library/LaunchAgents/com.meir.data-service.plist

# Start a service
launchctl load ~/Library/LaunchAgents/com.meir.data-service.plist

# Check status of all meir services
launchctl list | grep com.meir

# View live logs
tail -f ~/Library/Logs/portfolio-service.log
tail -f ~/Library/Logs/orchestrator.log
tail -f ~/Library/Logs/data-service.log
# etc. — all services log to ~/Library/Logs/<service-name>.log
```

### Stop all services
```bash
for svc in data-service technical-agent news-agent risk-agent backtest-service orchestrator portfolio-service frontend; do
  launchctl unload ~/Library/LaunchAgents/com.meir.$svc.plist
done
```

### Start all services
```bash
for svc in data-service technical-agent news-agent risk-agent backtest-service orchestrator portfolio-service frontend; do
  launchctl load ~/Library/LaunchAgents/com.meir.$svc.plist
done
```

## Alternative: Manual Start (dev mode with --reload)

```bash
# Install dependencies (first time only)
./scripts/setup.sh

# Start all services with hot-reload
./scripts/start-all.sh

# Frontend (separate terminal)
cd frontend/react-app && npm start
```

## Docker

```bash
docker-compose up --build
```

## Environment Variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
FINNHUB_API_KEY=your_key_here
ALPHA_VANTAGE_API_KEY=your_key_here
```

The LaunchAgents read API keys directly from the wrapper scripts in `~/Library/LaunchAgents/run-*.sh`.

## API Examples

### Get a trading decision
```bash
curl "http://localhost:8000/decide?symbol=AAPL"
```

### Add a stock to your portfolio
```bash
curl -X POST http://localhost:8006/portfolio/purchase \
  -H "Content-Type: application/json" \
  -d '{"symbol": "AAPL", "investment_amount": 1000}'
```

### Paper trade (simulated buy)
```bash
curl -X POST http://localhost:8006/paper/buy \
  -H "Content-Type: application/json" \
  -d '{"symbol": "NVDA", "investment_amount": 500}'
```

### Trigger a portfolio scan manually
```bash
curl -X POST "http://localhost:8006/scan"
```

### Check prediction accuracy
```bash
curl http://localhost:8006/accuracy
```

## Decision Logic

```
score = technical × 0.5 + news × 0.3 + risk × 0.2

score > +0.25  → BUY
score < -0.25  → SELL
otherwise      → HOLD
```

Confidence thresholds: low < 40% · mid 40–65% · high > 65%

## Automatic Scans (Portfolio Service)

The portfolio-service runs scheduled scans automatically:

| Time (UTC) | Time (Israel) | Action                              |
|------------|---------------|-------------------------------------|
| 13:00      | 15:00 (summer)| Pre-market scan of all holdings     |
| 21:30      | 23:30 (summer)| Post-market scan of all holdings    |
| 22:00      | 00:00 (summer)| Prediction outcome resolution       |

Scan results are saved to MongoDB and displayed in the "המניות שלי" tab.

## Frontend Tabs

| Tab              | Description                                               |
|------------------|-----------------------------------------------------------|
| 📊 ניתוח מניה    | Analyze any stock — BUY/SELL/HOLD with full indicators    |
| 💼 המניות שלי    | Real portfolio — P&L, avg cost, DCA, scan history         |
| 📝 מסחר נייר     | Paper trading — $5,000 simulated account                  |
| 📈 דיוק חיזויים  | Prediction accuracy — how often were the calls correct?   |

## Tech Stack

- **Backend:** Python 3.12 + FastAPI + Pydantic v2 + APScheduler
- **Database:** MongoDB (Motor async driver)
- **Market Data:** yfinance (primary) + Alpha Vantage + Finnhub
- **NLP:** NLTK VADER sentiment analysis
- **Frontend:** React 18 + TypeScript
- **Infrastructure:** macOS LaunchAgents (auto-start) + Docker (optional)
