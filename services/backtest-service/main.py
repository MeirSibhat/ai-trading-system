"""
Backtesting Service – tests the technical strategy against historical data.
Fetches 2 years of daily OHLCV from Yahoo Finance and simulates the strategy
day-by-day, measuring real predictive accuracy.
"""
import math
import time
import logging
from typing import Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backtest-service")

app = FastAPI(title="Backtest Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_SYMBOLS = {"AAPL", "TSLA", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "NFLX"}
YAHOO_CHART_URL   = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_HEADERS     = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://finance.yahoo.com/",
}

# Cache results – backtesting is expensive, cache for 6 hours
_cache: dict[str, dict] = {}
_cache_ts: dict[str, float] = {}
CACHE_TTL = 6 * 3600


# ── Indicator functions (duplicated from data-service for container isolation) ─

def _rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag = sum(gains[-period:]) / period
    al = sum(losses[-period:]) / period
    if al == 0 and ag == 0:
        return 50.0
    if al == 0:
        return 100.0
    return round(100 - 100 / (1 + ag / al), 2)


def _ema(data: list[float], period: int) -> list[float]:
    k = 2 / (period + 1)
    result = [data[0]]
    for p in data[1:]:
        result.append(p * k + result[-1] * (1 - k))
    return result


def _macd(closes: list[float]):
    if len(closes) < 35:
        return None, None, None
    fe = _ema(closes, 12)
    se = _ema(closes, 26)
    ml = [f - s for f, s in zip(fe[25:], se[25:])]
    if len(ml) < 9:
        return None, None, None
    sl = _ema(ml, 9)
    return ml[-1], sl[-1], ml[-1] - sl[-1]


def _bb_pct_b(closes: list[float], period: int = 20) -> Optional[float]:
    if len(closes) < period:
        return None
    w = closes[-period:]
    mid = sum(w) / period
    std = math.sqrt(sum((x - mid) ** 2 for x in w) / period)
    upper = mid + 2 * std
    lower = mid - 2 * std
    span  = upper - lower
    return round((closes[-1] - lower) / span, 4) if span > 0 else 0.5


def _ma(closes: list[float], period: int) -> Optional[float]:
    if len(closes) < period:
        return None
    return sum(closes[-period:]) / period


def _generate_signal(closes: list[float]) -> str:
    """Simplified signal from RSI + MACD + BB + MA50/200 (no weights – pure majority vote)."""
    votes = {"BUY": 0, "SELL": 0, "HOLD": 0}

    rsi = _rsi(closes)
    if rsi < 35:
        votes["BUY"] += 2
    elif rsi > 65:
        votes["SELL"] += 2
    else:
        votes["HOLD"] += 1

    macd_v, sig_v, _ = _macd(closes)
    if macd_v is not None:
        if macd_v > sig_v:
            votes["BUY"] += 1
        else:
            votes["SELL"] += 1

    pct_b = _bb_pct_b(closes)
    if pct_b is not None:
        if pct_b < 0.20:
            votes["BUY"] += 1
        elif pct_b > 0.80:
            votes["SELL"] += 1
        else:
            votes["HOLD"] += 1

    ma50  = _ma(closes, 50)
    ma200 = _ma(closes, 200)
    if ma50 and ma200:
        if ma50 > ma200:
            votes["BUY"] += 1
        else:
            votes["SELL"] += 1

    if votes["BUY"] > votes["SELL"] and votes["BUY"] > votes["HOLD"]:
        return "BUY"
    if votes["SELL"] > votes["BUY"] and votes["SELL"] > votes["HOLD"]:
        return "SELL"
    return "HOLD"


# ── Yahoo data fetch ──────────────────────────────────────────────────────────

def fetch_2y_daily(symbol: str) -> list[float]:
    url    = YAHOO_CHART_URL.format(symbol=symbol)
    params = {"range": "2y", "interval": "1d", "includePrePost": "false"}

    resp = None
    for attempt in range(3):
        resp = requests.get(url, headers=YAHOO_HEADERS, params=params, timeout=25)
        if resp.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt)
            continue
        break

    if not resp or not resp.ok:
        raise ValueError(f"Yahoo HTTP {resp.status_code if resp else 'error'}")

    payload = resp.json()
    result  = payload.get("chart", {}).get("result")
    if not result:
        raise ValueError("No data from Yahoo Finance")

    q = result[0].get("indicators", {}).get("quote", [{}])[0]
    closes = [float(v) for v in (q.get("close") or []) if v is not None]
    if len(closes) < 220:
        raise ValueError(f"Insufficient history: {len(closes)} days (need 220+)")
    return closes


# ── Backtesting engine ────────────────────────────────────────────────────────

def run_backtest(closes: list[float], lookahead: int = 5, win_threshold: float = 0.01) -> dict:
    """
    Simulate strategy on historical data.
    For each day from day 200 onwards, generate signal and check
    if price moved in the predicted direction after `lookahead` days.
    """
    trades = []
    start_idx = 200  # need 200 days of history for MA200

    for i in range(start_idx, len(closes) - lookahead):
        history = closes[:i + 1]
        signal  = _generate_signal(history)

        if signal == "HOLD":
            continue

        entry  = closes[i]
        future = closes[i + lookahead]
        ret    = (future - entry) / entry  # actual return

        if signal == "BUY":
            win = ret >= win_threshold
            trade_return = ret
        else:  # SELL
            win = ret <= -win_threshold
            trade_return = -ret  # positive if price fell (short profit)

        trades.append({
            "day":    i,
            "signal": signal,
            "entry":  round(entry, 2),
            "exit":   round(future, 2),
            "return_pct": round(ret * 100, 2),
            "trade_return": round(trade_return * 100, 2),
            "win":    win,
        })

    if not trades:
        return {"error": "No trades generated in backtest window"}

    wins   = [t for t in trades if t["win"]]
    losses = [t for t in trades if not t["win"]]

    win_rate = round(len(wins) / len(trades), 4)

    all_returns = [t["trade_return"] for t in trades]
    avg_return  = round(sum(all_returns) / len(all_returns), 3)

    win_returns  = [t["trade_return"] for t in wins]
    loss_returns = [t["trade_return"] for t in losses]

    avg_win  = round(sum(win_returns) / len(win_returns), 3) if win_returns  else 0.0
    avg_loss = round(sum(loss_returns) / len(loss_returns), 3) if loss_returns else 0.0

    # Profit factor = total win / total loss
    total_win  = sum(w for w in win_returns if w > 0)
    total_loss = abs(sum(l for l in loss_returns if l < 0))
    profit_factor = round(total_win / total_loss, 2) if total_loss > 0 else 99.0

    # Approximate Sharpe ratio (annualised, assuming 252 trading days)
    mean_r = avg_return / 100
    if len(all_returns) > 1:
        std_r = math.sqrt(sum((r / 100 - mean_r) ** 2 for r in all_returns) / len(all_returns))
        trades_per_year = 252 / 5  # roughly 50 trades/year with 5-day holding
        sharpe = round((mean_r * trades_per_year) / (std_r * math.sqrt(trades_per_year) + 1e-9), 2)
    else:
        sharpe = 0.0

    # Recent accuracy (last 30 trades)
    recent = trades[-30:] if len(trades) >= 30 else trades
    recent_win_rate = round(sum(1 for t in recent if t["win"]) / len(recent), 4)

    buy_trades  = [t for t in trades if t["signal"] == "BUY"]
    sell_trades = [t for t in trades if t["signal"] == "SELL"]

    return {
        "total_trades":          len(trades),
        "buy_trades":            len(buy_trades),
        "sell_trades":           len(sell_trades),
        "win_rate":              win_rate,
        "win_rate_pct":          round(win_rate * 100, 1),
        "recent_win_rate_pct":   round(recent_win_rate * 100, 1),
        "avg_return_pct":        avg_return,
        "avg_win_pct":           avg_win,
        "avg_loss_pct":          avg_loss,
        "profit_factor":         profit_factor,
        "sharpe_ratio":          sharpe,
        "best_trade_pct":        round(max(all_returns), 2),
        "worst_trade_pct":       round(min(all_returns), 2),
        "lookahead_days":        lookahead,
        "win_threshold_pct":     win_threshold * 100,
        "history_days_used":     len(closes),
        "strategy_grade":        _grade(win_rate, profit_factor, sharpe),
    }


def _grade(win_rate: float, profit_factor: float, sharpe: float) -> str:
    score = 0
    if win_rate >= 0.60:
        score += 3
    elif win_rate >= 0.55:
        score += 2
    elif win_rate >= 0.50:
        score += 1

    if profit_factor >= 1.5:
        score += 3
    elif profit_factor >= 1.2:
        score += 2
    elif profit_factor >= 1.0:
        score += 1

    if sharpe >= 1.0:
        score += 2
    elif sharpe >= 0.5:
        score += 1

    if score >= 7:
        return "A – Strong edge detected"
    if score >= 5:
        return "B – Moderate edge"
    if score >= 3:
        return "C – Weak edge, use caution"
    return "D – No consistent edge found"


# ── API ───────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "backtest-service", "version": "1.0.0"}


@app.get("/backtest")
def backtest(symbol: str, lookahead: int = 5):
    symbol = symbol.upper()
    if symbol not in SUPPORTED_SYMBOLS:
        raise HTTPException(status_code=404, detail=f"Symbol '{symbol}' not supported.")
    if lookahead < 1 or lookahead > 20:
        raise HTTPException(status_code=400, detail="lookahead must be 1-20")

    cache_key = f"{symbol}:{lookahead}"
    if cache_key in _cache and (time.time() - _cache_ts.get(cache_key, 0)) < CACHE_TTL:
        logger.info(f"Cache hit for backtest {cache_key}")
        return {**_cache[cache_key], "cached": True}

    try:
        logger.info(f"Running backtest for {symbol} (lookahead={lookahead})...")
        closes = fetch_2y_daily(symbol)
        result = run_backtest(closes, lookahead=lookahead)
        result["symbol"] = symbol
        result["cached"] = False

        _cache[cache_key]    = result
        _cache_ts[cache_key] = time.time()
        logger.info(f"Backtest {symbol}: win_rate={result.get('win_rate_pct')}%, grade={result.get('strategy_grade')}")
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Backtest error for {symbol}: {e}")
        raise HTTPException(status_code=503, detail=f"Backtest failed: {e}")
