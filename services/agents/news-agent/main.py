import os
import time
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("news-agent")

app = FastAPI(title="News Agent", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FINNHUB_API_KEY  = os.getenv("FINNHUB_API_KEY", "")
FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
CACHE_TTL_SECONDS = 60 * 60  # 1 hour

# ── VADER setup ───────────────────────────────────────────────────────────────
_sia = None

def get_sia():
    global _sia
    if _sia is not None:
        return _sia
    try:
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            logger.info("Downloading VADER lexicon...")
            nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
        # Financial-domain adjustments
        sia.lexicon.update({
            "bullish": 3.0,  "bearish": -3.0,
            "outperform": 2.5, "underperform": -2.5, "overweight": 2.0,
            "beat": 2.2,  "beats": 2.2,  "exceeded": 2.0, "exceeds": 2.0,
            "miss":  -2.2, "missed": -2.2, "misses": -2.2,
            "upgrade":   2.5, "downgrade": -2.5,
            "buyback":   2.0, "dividend": 1.8, "split": 1.5,
            "acquisition": 1.8, "merger": 1.5, "partnership": 1.5,
            "record":    2.0, "milestone": 1.8, "breakthrough": 2.0,
            "layoffs":  -2.5, "cut": -1.5, "cuts": -1.5,
            "bankruptcy": -3.5, "default": -3.0, "insolvency": -3.2,
            "fraud":    -3.5, "scandal": -3.0, "investigation": -2.0, "probe": -2.0,
            "recall":   -2.5, "fine": -2.0, "penalty": -2.0,
            "surge":     2.5, "soar": 2.5, "rally": 2.0, "rebound": 1.8,
            "plunge":   -2.5, "crash": -3.0, "tumble": -2.0, "slump": -2.0,
            "shortfall": -2.0, "deficit": -1.8, "loss": -1.5,
            "profit":    2.0, "revenue": 1.5, "growth": 2.0,
            "raised":    1.8, "raises": 1.8,  # guidance raised
            "lowered":  -1.8, "lowers": -1.8,
        })
        _sia = sia
        logger.info("VADER sentiment analyser loaded with financial lexicon.")
        return sia
    except Exception as e:
        logger.warning(f"VADER unavailable ({e}), falling back to keyword scoring.")
        return None


# ── Fallback keyword scorer ───────────────────────────────────────────────────
import re

POSITIVE_WORDS = {
    "beat", "beats", "exceeded", "exceeds", "surpassed", "record", "growth",
    "profit", "gains", "bullish", "upgrade", "strong", "partnership", "innovation",
    "expansion", "breakout", "revenue", "soars", "rallies", "rises", "outperforms",
    "positive", "upbeat", "optimistic", "boost", "surge", "buyback", "dividend",
    "acquisition", "approved", "wins", "rebound", "higher", "tops", "milestone",
}

NEGATIVE_WORDS = {
    "miss", "missed", "losses", "decline", "downgrade", "bearish", "lawsuit",
    "fraud", "recall", "bankruptcy", "drop", "falls", "slumps", "weak",
    "disappoints", "layoffs", "investigation", "concern", "negative", "warning",
    "crash", "plunge", "tumble", "lower", "shortfall", "delay", "probe",
    "fine", "penalty", "cuts", "cutting", "slowdown", "debt", "default",
}

NEGATION_WORDS = {"not", "no", "never", "without", "fails", "failed", "unable", "despite"}


def _keyword_score(headline: str) -> float:
    words = re.findall(r"[a-z]+", headline.lower())
    pos, neg = 0, 0
    for i, word in enumerate(words):
        negated = i > 0 and words[i - 1] in NEGATION_WORDS
        if word in POSITIVE_WORDS:
            neg += 1 if negated else 0
            pos += 0 if negated else 1
        elif word in NEGATIVE_WORDS:
            pos += 1 if negated else 0
            neg += 0 if negated else 1
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def score_headline(headline: str) -> float:
    sia = get_sia()
    if sia is not None:
        scores = sia.polarity_scores(headline)
        return round(scores["compound"], 4)  # already in -1..+1
    # Fallback: normalize keyword score to -1..+1 range
    return _keyword_score(headline)


# ── Cache ─────────────────────────────────────────────────────────────────────

@dataclass
class CacheEntry:
    data: dict
    fetched_at: float = field(default_factory=time.time)

    def is_fresh(self) -> bool:
        return (time.time() - self.fetched_at) < CACHE_TTL_SECONDS

    def age_minutes(self) -> int:
        return int((time.time() - self.fetched_at) / 60)


_cache: dict[str, CacheEntry] = {}


class AnalyzeRequest(BaseModel):
    symbol: str
    headlines: Optional[list[str]] = None


def fetch_finnhub_headlines(symbol: str, days: int = 7) -> list[str]:
    to_date   = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    resp = requests.get(
        FINNHUB_NEWS_URL,
        params={"symbol": symbol, "from": from_date, "to": to_date, "token": FINNHUB_API_KEY},
        timeout=10,
    )
    resp.raise_for_status()
    articles = resp.json()
    return [a["headline"] for a in articles if a.get("headline")][:15]


def get_cached_or_fetch(symbol: str) -> dict:
    entry = _cache.get(symbol)
    if entry and entry.is_fresh():
        return {**entry.data, "cache_age_minutes": entry.age_minutes(), "cached": True}

    headlines = fetch_finnhub_headlines(symbol)

    scores = [score_headline(h) for h in headlines]
    avg_score    = round(sum(scores) / len(scores), 4) if scores else 0.0
    bullish_count = sum(1 for s in scores if s > 0.05)
    bearish_count = sum(1 for s in scores if s < -0.05)
    total = len(scores) or 1

    result = {
        "headlines":      headlines,
        "scores":         scores,
        "avg_score":      avg_score,
        "bullish_pct":    round(bullish_count / total, 3),
        "bearish_pct":    round(bearish_count / total, 3),
        "articles_count": len(headlines),
    }
    _cache[symbol] = CacheEntry(data=result)
    logger.info(f"Cached news for {symbol} ({len(headlines)} articles, avg={avg_score:+.3f})")
    return {**result, "cache_age_minutes": 0, "cached": False}


def build_signal(avg_score: float, bullish_pct: float, bearish_pct: float, count: int) -> dict:
    net = bullish_pct - bearish_pct

    # No news = no signal
    if count == 0:
        return {
            "signal": "HOLD", "confidence": 0.4,
            "reason": "No recent news available",
        }

    # VADER compound: > 0.05 positive, < -0.05 negative
    if avg_score > 0.15 or net > 0.30:
        signal = "BUY"
        confidence = round(min(0.50 + abs(avg_score) * 0.35 + net * 0.15, 0.88), 3)
        direction  = "bullish"
    elif avg_score < -0.15 or net < -0.30:
        signal = "SELL"
        confidence = round(min(0.50 + abs(avg_score) * 0.35 + abs(net) * 0.15, 0.88), 3)
        direction  = "bearish"
    elif avg_score > 0.05 or net > 0.10:
        signal = "BUY"
        confidence = round(0.52 + abs(avg_score) * 0.15, 3)
        direction  = "mildly bullish"
    elif avg_score < -0.05 or net < -0.10:
        signal = "SELL"
        confidence = round(0.52 + abs(avg_score) * 0.15, 3)
        direction  = "mildly bearish"
    else:
        signal = "HOLD"
        confidence = 0.45
        direction  = "neutral"

    reason = (
        f"News sentiment: {direction} "
        f"(score={avg_score:+.3f}, bullish={bullish_pct:.0%}, "
        f"bearish={bearish_pct:.0%}, n={count})"
    )
    return {"signal": signal, "confidence": confidence, "reason": reason}


@app.get("/health")
def health():
    sia_available = get_sia() is not None
    return {
        "status": "ok",
        "service": "news-agent",
        "version": "3.0.0",
        "finnhub_configured": bool(FINNHUB_API_KEY),
        "vader_available": sia_available,
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    symbol = req.symbol.upper()

    if not FINNHUB_API_KEY:
        return {
            "signal": "HOLD", "confidence": 0.4,
            "reason": "FINNHUB_API_KEY not configured – news analysis skipped",
            "agent": "news-agent", "error": "missing_api_key",
        }

    try:
        data = get_cached_or_fetch(symbol)
    except requests.HTTPError as e:
        logger.error(f"Finnhub HTTP error for {symbol}: {e}")
        return {
            "signal": "HOLD", "confidence": 0.35,
            "reason": f"News fetch failed (HTTP {e.response.status_code})",
            "agent": "news-agent", "error": str(e),
        }
    except Exception as e:
        logger.error(f"News error for {symbol}: {e}")
        return {
            "signal": "HOLD", "confidence": 0.35,
            "reason": "News data unavailable",
            "agent": "news-agent", "error": str(e),
        }

    sig = build_signal(
        data["avg_score"], data["bullish_pct"],
        data["bearish_pct"], data["articles_count"],
    )

    return {
        **sig,
        "agent":             "news-agent",
        "data_source":       "Finnhub (VADER NLP)",
        "headlines":         data.get("headlines", []),
        "headlines_count":   data["articles_count"],
        "avg_score":         data["avg_score"],
        "bullish_pct":       data["bullish_pct"],
        "bearish_pct":       data["bearish_pct"],
        "cached":            data.get("cached", False),
        "cache_age_minutes": data.get("cache_age_minutes", 0),
    }
