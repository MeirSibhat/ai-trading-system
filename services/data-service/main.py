import math
import os
import re
import time
import logging
from dataclasses import dataclass, field

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("data-service")

app = FastAPI(title="Data Service", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CACHE_TTL_SECONDS = 300  # 5 minutes
# Ticker validation: allow any 1-5 letter uppercase symbol; unknown ones go straight to Yahoo Finance
_SYMBOL_RE = re.compile(r"^[A-Z]{1,5}$")

FINNHUB_API_KEY       = os.getenv("FINNHUB_API_KEY", "")
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "")

FINNHUB_BASE    = "https://finnhub.io/api/v1"
AV_BASE         = "https://www.alphavantage.co/query"
YAHOO_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_HEADERS   = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://finance.yahoo.com/",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "same-origin",
}


@dataclass
class CacheEntry:
    data: dict
    fetched_at: float = field(default_factory=time.time)

    def is_fresh(self) -> bool:
        return (time.time() - self.fetched_at) < CACHE_TTL_SECONDS

    def age_minutes(self) -> int:
        return int((time.time() - self.fetched_at) / 60)


_cache: dict[str, CacheEntry] = {}


# ── Indicator calculations ────────────────────────────────────────────────────

def calculate_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0 and avg_gain == 0:
        return 50.0
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)


def calculate_volatility(closes: list[float]) -> float:
    if len(closes) < 2:
        return 0.0
    returns = [(closes[i] - closes[i - 1]) / closes[i - 1] for i in range(1, len(closes))]
    avg = sum(returns) / len(returns)
    variance = sum((r - avg) ** 2 for r in returns) / len(returns)
    return round(math.sqrt(variance), 4)


def _ema(data: list[float], period: int) -> list[float]:
    """Returns full EMA series."""
    if not data or period <= 0:
        return []
    k = 2 / (period + 1)
    result = [data[0]]
    for price in data[1:]:
        result.append(price * k + result[-1] * (1 - k))
    return result


def calculate_macd(closes: list[float], fast: int = 12, slow: int = 26, signal: int = 9):
    """Returns (macd_val, signal_val, histogram_val) or (None, None, None)."""
    if len(closes) < slow + signal:
        return None, None, None
    fast_ema = _ema(closes, fast)
    slow_ema = _ema(closes, slow)
    macd_line = [f - s for f, s in zip(fast_ema[slow - 1:], slow_ema[slow - 1:])]
    if len(macd_line) < signal:
        return None, None, None
    sig_line = _ema(macd_line, signal)
    histogram = [m - s for m, s in zip(macd_line[signal - 1:], sig_line[signal - 1:])]
    return round(macd_line[-1], 4), round(sig_line[-1], 4), round(histogram[-1], 4)


def calculate_bollinger_bands(closes: list[float], period: int = 20, num_std: float = 2.0):
    """Returns (upper, middle, lower, bandwidth_pct, pct_b) or Nones."""
    if len(closes) < period:
        return None, None, None, None, None
    window = closes[-period:]
    middle = sum(window) / period
    variance = sum((x - middle) ** 2 for x in window) / period
    std = math.sqrt(variance)
    upper = round(middle + num_std * std, 2)
    lower = round(middle - num_std * std, 2)
    middle = round(middle, 2)
    bandwidth = round((upper - lower) / middle * 100, 2) if middle > 0 else None
    span = upper - lower
    pct_b = round((closes[-1] - lower) / span, 4) if span > 0 else 0.5
    return upper, middle, lower, bandwidth, pct_b


def calculate_stoch_rsi(closes: list[float], rsi_period: int = 14, stoch_period: int = 14):
    """Returns (K, D) in 0-100 or (None, None)."""
    if len(closes) < rsi_period + stoch_period + 2:
        return None, None
    rsi_series = [calculate_rsi(closes[:i + 1], rsi_period) for i in range(rsi_period, len(closes))]
    if len(rsi_series) < stoch_period + 2:
        return None, None
    k_values = []
    for offset in range(2, -1, -1):
        idx = len(rsi_series) - 1 - offset
        window = rsi_series[max(0, idx - stoch_period + 1): idx + 1]
        lo, hi = min(window), max(window)
        if hi == lo:
            k_values.append(50.0)
        else:
            k_values.append(round((rsi_series[idx] - lo) / (hi - lo) * 100, 2))
    k = round(k_values[-1], 2)
    d = round(sum(k_values) / 3, 2)
    return k, d


def calculate_atr(highs: list[float], lows: list[float], closes: list[float], period: int = 14):
    """Average True Range."""
    if len(highs) < period + 1:
        return None
    true_ranges = []
    for i in range(1, len(highs)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        true_ranges.append(tr)
    return round(sum(true_ranges[-period:]) / period, 4)


def calculate_volume_ma(volumes: list[int], period: int = 20):
    if len(volumes) < period:
        return None
    return int(sum(volumes[-period:]) / period)


def build_result(symbol, current_price, prev_close, open_, high, low, volume,
                 closes, highs=None, lows=None, volumes=None,
                 currency="USD", exchange="", source=""):
    change = round(current_price - prev_close, 2)
    change_pct = round((change / prev_close) * 100, 2) if prev_close else 0.0

    rsi = calculate_rsi(closes)
    ma_50  = round(sum(closes[-50:])  / 50,  2) if len(closes) >= 50  else None
    ma_200 = round(sum(closes[-200:]) / 200, 2) if len(closes) >= 200 else None
    volatility = calculate_volatility(closes[-30:])

    macd_val, macd_sig, macd_hist = calculate_macd(closes)
    bb_upper, bb_mid, bb_lower, bb_bw, bb_pct_b = calculate_bollinger_bands(closes)
    stoch_k, stoch_d = calculate_stoch_rsi(closes)

    atr = None
    if highs and lows and len(highs) >= 15:
        atr = calculate_atr(highs, lows, closes)

    volume_ma_20 = None
    volume_ratio = None
    if volumes and len(volumes) >= 20:
        volume_ma_20 = calculate_volume_ma(volumes)
        if volume_ma_20 and volume_ma_20 > 0:
            volume_ratio = round(volume / volume_ma_20, 2)

    return {
        "symbol": symbol,
        "price": current_price,
        "open": open_,
        "high": high,
        "low": low,
        "close": current_price,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "volume": volume,
        "rsi": rsi,
        "ma_50": ma_50,
        "ma_200": ma_200,
        "volatility": volatility,
        "macd": macd_val,
        "macd_signal": macd_sig,
        "macd_histogram": macd_hist,
        "bb_upper": bb_upper,
        "bb_middle": bb_mid,
        "bb_lower": bb_lower,
        "bb_bandwidth": bb_bw,
        "bb_pct_b": bb_pct_b,
        "stoch_k": stoch_k,
        "stoch_d": stoch_d,
        "atr": atr,
        "volume_ma_20": volume_ma_20,
        "volume_ratio": volume_ratio,
        "currency": currency,
        "exchange": exchange,
        "data_source": source,
        "history_days": len(closes),
    }


# ── Source 1: Finnhub quote + Alpha Vantage history ───────────────────────────

def fetch_from_finnhub(symbol: str) -> dict:
    if not FINNHUB_API_KEY:
        raise ValueError("Finnhub: API key not configured")
    if not ALPHA_VANTAGE_API_KEY:
        raise ValueError("Alpha Vantage key needed for historical data")

    logger.info(f"[Finnhub] Fetching quote for {symbol}...")
    q_resp = requests.get(
        f"{FINNHUB_BASE}/quote",
        params={"symbol": symbol, "token": FINNHUB_API_KEY},
        timeout=10,
    )
    q_resp.raise_for_status()
    q = q_resp.json()
    if not q.get("c"):
        raise ValueError(f"Finnhub: no quote data for {symbol}")

    current_price = round(float(q["c"]), 2)
    prev_close    = round(float(q["pc"]), 2)
    open_         = round(float(q["o"]), 2)
    high          = round(float(q["h"]), 2)
    low           = round(float(q["l"]), 2)
    volume        = int(q.get("v", 0) or 0)

    logger.info(f"[Alpha Vantage] Fetching history for {symbol}...")
    av_resp = requests.get(
        AV_BASE,
        params={
            "function": "TIME_SERIES_DAILY",
            "symbol": symbol,
            "outputsize": "compact",
            "apikey": ALPHA_VANTAGE_API_KEY,
        },
        timeout=20,
    )
    av_resp.raise_for_status()
    av_data = av_resp.json()

    if "Error Message" in av_data or "Note" in av_data or "Information" in av_data:
        msg = av_data.get("Error Message") or av_data.get("Note") or av_data.get("Information")
        raise ValueError(f"Alpha Vantage history: {msg}")

    ts = av_data.get("Time Series (Daily)", {})
    if not ts:
        raise ValueError(f"Alpha Vantage: no history for {symbol}")

    sorted_dates = sorted(ts.keys())
    closes  = [float(ts[d]["4. close"])  for d in sorted_dates]
    highs   = [float(ts[d]["2. high"])   for d in sorted_dates]
    lows    = [float(ts[d]["3. low"])    for d in sorted_dates]
    volumes = [int(ts[d]["5. volume"])   for d in sorted_dates]

    if volume == 0 and volumes:
        volume = volumes[-1]

    return build_result(
        symbol, current_price, prev_close,
        open_=open_, high=high, low=low, volume=volume,
        closes=closes, highs=highs, lows=lows, volumes=volumes,
        currency="USD", exchange="",
        source="Finnhub (quote) + Alpha Vantage (history)",
    )


# ── Source 2: Alpha Vantage only ──────────────────────────────────────────────

def fetch_from_alpha_vantage(symbol: str) -> dict:
    if not ALPHA_VANTAGE_API_KEY:
        raise ValueError("Alpha Vantage: API key not configured")

    logger.info(f"[Alpha Vantage] Fetching {symbol}...")
    resp = requests.get(
        AV_BASE,
        params={
            "function": "TIME_SERIES_DAILY",
            "symbol": symbol,
            "outputsize": "compact",
            "apikey": ALPHA_VANTAGE_API_KEY,
        },
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()

    if "Error Message" in data:
        raise ValueError(f"Alpha Vantage: {data['Error Message']}")
    if "Note" in data:
        raise ValueError("Alpha Vantage: rate limit (25 req/day)")
    if "Information" in data:
        raise ValueError(f"Alpha Vantage: {data['Information']}")

    ts = data.get("Time Series (Daily)", {})
    if not ts:
        raise ValueError(f"Alpha Vantage: no time series for {symbol}")

    sorted_dates = sorted(ts.keys())
    closes  = [float(ts[d]["4. close"]) for d in sorted_dates]
    highs   = [float(ts[d]["2. high"])  for d in sorted_dates]
    lows    = [float(ts[d]["3. low"])   for d in sorted_dates]
    volumes = [int(ts[d]["5. volume"])  for d in sorted_dates]

    current = round(closes[-1], 2)
    prev    = round(closes[-2], 2) if len(closes) > 1 else current

    return build_result(
        symbol, current, prev,
        open_=round(float(ts[sorted_dates[-1]]["1. open"]), 2),
        high=round(highs[-1], 2),
        low=round(lows[-1], 2),
        volume=volumes[-1],
        closes=closes, highs=highs, lows=lows, volumes=volumes,
        currency="USD", exchange="",
        source="Alpha Vantage (~15 min delay)",
    )


# ── Source 3: Yahoo Finance ───────────────────────────────────────────────────

def fetch_from_yahoo(symbol: str) -> dict:
    logger.info(f"[Yahoo] Fetching {symbol}...")
    url = YAHOO_CHART_URL.format(symbol=symbol)
    params = {"range": "1y", "interval": "1d", "includePrePost": "false"}

    resp = None
    for attempt in range(3):
        resp = requests.get(url, headers=YAHOO_HEADERS, params=params, timeout=20)
        if resp.status_code == 429:
            wait = 2 ** (attempt + 1)
            logger.warning(f"[Yahoo] Rate limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        if resp.status_code in (500, 502, 503, 504):
            wait = 2 ** attempt
            logger.warning(f"[Yahoo] Server error {resp.status_code}, retrying in {wait}s...")
            time.sleep(wait)
            continue
        break

    if resp is None or not resp.ok:
        code = resp.status_code if resp is not None else "no response"
        raise ValueError(f"Yahoo Finance: HTTP {code}")

    payload = resp.json()
    result = payload.get("chart", {}).get("result")
    if not result:
        raise ValueError(f"Yahoo Finance: no data for {symbol}")

    result = result[0]
    meta = result["meta"]
    timestamps = result.get("timestamp", [])
    q = result.get("indicators", {}).get("quote", [{}])[0]

    raw_closes  = q.get("close",  [])
    raw_opens   = q.get("open",   [])
    raw_highs   = q.get("high",   [])
    raw_lows    = q.get("low",    [])
    raw_volumes = q.get("volume", [])

    # Build aligned OHLCV arrays (skip None entries but keep alignment)
    closes, highs, lows, volumes = [], [], [], []
    for i in range(len(raw_closes)):
        c = raw_closes[i]
        h = raw_highs[i] if i < len(raw_highs) else None
        l = raw_lows[i]  if i < len(raw_lows)  else None
        v = raw_volumes[i] if i < len(raw_volumes) else None
        if c is None:
            continue
        closes.append(float(c))
        highs.append(float(h) if h is not None else float(c))
        lows.append(float(l)  if l is not None else float(c))
        volumes.append(int(v) if v is not None else 0)

    opens = [float(v) for v in raw_opens if v is not None]

    if not closes:
        raise ValueError(f"Yahoo Finance: empty price data for {symbol}")

    current_price = round(float(meta.get("regularMarketPrice", closes[-1])), 2)
    prev_close    = round(closes[-2], 2) if len(closes) >= 2 else round(closes[-1], 2)

    return build_result(
        symbol, current_price, prev_close,
        open_=round(opens[-1], 2) if opens else current_price,
        high=round(highs[-1], 2),
        low=round(lows[-1], 2),
        volume=volumes[-1] if volumes else 0,
        closes=closes, highs=highs, lows=lows, volumes=volumes,
        currency=meta.get("currency", "USD"),
        exchange=meta.get("exchangeName", ""),
        source="Yahoo Finance (~15 min delay)",
    )


# ── Fetch with fallback chain ─────────────────────────────────────────────────

def fetch_real_data(symbol: str) -> dict:
    errors = {}

    try:
        return fetch_from_finnhub(symbol)
    except Exception as e:
        errors["finnhub"] = str(e)
        logger.warning(f"[Finnhub] Failed for {symbol}: {e}")

    try:
        return fetch_from_alpha_vantage(symbol)
    except Exception as e:
        errors["alpha_vantage"] = str(e)
        logger.warning(f"[Alpha Vantage] Failed for {symbol}: {e}")

    try:
        return fetch_from_yahoo(symbol)
    except Exception as e:
        errors["yahoo"] = str(e)
        logger.error(f"[Yahoo] Failed for {symbol}: {e}")

    raise ValueError(f"All data sources failed for {symbol}: {errors}")


def get_cached_or_fetch(symbol: str) -> dict:
    entry = _cache.get(symbol)
    if entry and entry.is_fresh():
        logger.info(f"Cache hit for {symbol} (age: {entry.age_minutes()} min)")
        return {**entry.data, "cache_age_minutes": entry.age_minutes(), "cached": True}
    data = fetch_real_data(symbol)
    _cache[symbol] = CacheEntry(data=data)
    logger.info(f"Cached {symbol} [{data['data_source']}]")
    return {**data, "cache_age_minutes": 0, "cached": False}


# ── API ───────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "data-service",
        "version": "3.0.0",
        "sources": {
            "1_primary":     f"Finnhub+AV ({'configured' if FINNHUB_API_KEY and ALPHA_VANTAGE_API_KEY else 'KEY MISSING'})",
            "2_fallback":    f"Alpha Vantage ({'configured' if ALPHA_VANTAGE_API_KEY else 'KEY MISSING'})",
            "3_last_resort": "Yahoo Finance (no key needed)",
        },
    }


@app.get("/market-data")
def get_market_data(symbol: str):
    symbol = symbol.upper()
    if not _SYMBOL_RE.match(symbol):
        raise HTTPException(status_code=400, detail=f"Invalid symbol '{symbol}'. Use 1-5 uppercase letters.")
    try:
        return get_cached_or_fetch(symbol)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error fetching {symbol}: {e}")
        raise HTTPException(status_code=503, detail=f"Failed to fetch data: {e}")


@app.get("/symbols")
def list_symbols():
    return {"note": "Any valid ticker symbol is accepted (1-5 letters)."}


@app.get("/chart-data")
def get_chart_data(symbol: str, period: str = "1m"):
    symbol = symbol.upper()
    if not _SYMBOL_RE.match(symbol):
        raise HTTPException(status_code=400, detail=f"Invalid symbol '{symbol}'.")

    PERIOD_MAP = {
        "1d": ("1d",  "5m"),
        "1w": ("5d",  "15m"),
        "1m": ("1mo", "1d"),
        "1y": ("1y",  "1d"),
    }
    if period not in PERIOD_MAP:
        raise HTTPException(status_code=400, detail=f"period must be one of {list(PERIOD_MAP)}")

    yahoo_range, yahoo_interval = PERIOD_MAP[period]

    try:
        url = YAHOO_CHART_URL.format(symbol=symbol)
        params = {"range": yahoo_range, "interval": yahoo_interval, "includePrePost": "false"}

        resp = None
        for attempt in range(3):
            resp = requests.get(url, headers=YAHOO_HEADERS, params=params, timeout=20)
            if resp.status_code == 429:
                time.sleep(2 ** (attempt + 1))
                continue
            if resp.status_code in (500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            break

        if not resp or not resp.ok:
            raise ValueError(f"Yahoo HTTP {resp.status_code if resp else 'no response'}")

        payload = resp.json()
        result  = payload.get("chart", {}).get("result")
        if not result:
            raise ValueError("No chart data returned")

        result     = result[0]
        meta       = result["meta"]
        timestamps = result.get("timestamp", [])
        q          = result.get("indicators", {}).get("quote", [{}])[0]

        opens   = q.get("open",   [])
        highs_r = q.get("high",   [])
        lows_r  = q.get("low",    [])
        closes_r = q.get("close", [])
        volumes = q.get("volume", [])

        import datetime
        candles = []
        for i, ts in enumerate(timestamps):
            o = opens[i]   if i < len(opens)    else None
            h = highs_r[i] if i < len(highs_r)  else None
            l = lows_r[i]  if i < len(lows_r)   else None
            c = closes_r[i] if i < len(closes_r) else None
            v = volumes[i]  if i < len(volumes)  else 0
            if None in (o, h, l, c):
                continue
            t = (datetime.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
                 if yahoo_interval == "1d" else ts)
            candles.append({
                "time":   t,
                "open":   round(float(o), 2),
                "high":   round(float(h), 2),
                "low":    round(float(l), 2),
                "close":  round(float(c), 2),
                "volume": int(v) if v else 0,
            })

        if not candles:
            raise ValueError("Empty candle data")

        # Add Bollinger Bands overlay for daily charts
        bb_bands = None
        if yahoo_interval == "1d" and len(candles) >= 20:
            all_closes = [c["close"] for c in candles]
            bb_bands = []
            for i in range(len(candles)):
                if i < 19:
                    bb_bands.append({"time": candles[i]["time"], "upper": None, "middle": None, "lower": None})
                else:
                    window = all_closes[i - 19: i + 1]
                    mid = sum(window) / 20
                    std = math.sqrt(sum((x - mid) ** 2 for x in window) / 20)
                    bb_bands.append({
                        "time": candles[i]["time"],
                        "upper":  round(mid + 2 * std, 2),
                        "middle": round(mid, 2),
                        "lower":  round(mid - 2 * std, 2),
                    })

        first_close = candles[0]["close"]
        last_close  = candles[-1]["close"]
        change_pct  = round(((last_close - first_close) / first_close) * 100, 2)
        trend       = "up" if change_pct > 0.3 else "down" if change_pct < -0.3 else "flat"

        return {
            "symbol":        symbol,
            "period":        period,
            "interval":      yahoo_interval,
            "candles":       candles,
            "bb_bands":      bb_bands,
            "trend":         trend,
            "change_pct":    change_pct,
            "current_price": last_close,
            "data_source":   "Yahoo Finance",
        }

    except Exception as e:
        logger.error(f"Chart data error for {symbol} ({period}): {e}")
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/cache-status")
def cache_status():
    return {
        symbol: {
            "age_minutes": entry.age_minutes(),
            "fresh": entry.is_fresh(),
            "source": entry.data.get("data_source", ""),
        }
        for symbol, entry in _cache.items()
    }
