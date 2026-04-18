"""
Portfolio Service v2.0 — Port 8006
MongoDB-backed. Tracks investment amounts, average cost, fractional shares, P&L.
Auto-scans: 13:00 UTC (pre-market) and 21:30 UTC (post-market).
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional

import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("portfolio-service")

# ── config ─────────────────────────────────────────────────────────────────────
MONGO_URI        = os.getenv("MONGO_URI",        "mongodb://localhost:27017")
DB_NAME          = os.getenv("DB_NAME",          "trading_portfolio")
DATA_SERVICE_URL = os.getenv("DATA_SERVICE_URL", "http://localhost:8001")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8000")
NEWS_AGENT_URL   = os.getenv("NEWS_AGENT_URL",   "http://localhost:8003")
PORTFOLIO_VALUE  = float(os.getenv("PORTFOLIO_VALUE", "100000"))
REQUEST_TIMEOUT  = 20.0

# Prediction-accuracy timeframes (trading days)
TIMEFRAMES = {"5d": 5, "10d": 10, "21d": 21, "63d": 63}

# ── MongoDB ────────────────────────────────────────────────────────────────────
mongo_client: AsyncIOMotorClient = None   # type: ignore


def mdb():
    return mongo_client[DB_NAME]


# ── Pydantic models ─────────────────────────────────────────────────────────────

class PurchaseIn(BaseModel):
    symbol:            str
    investment_amount: float             # total dollars to invest
    price_per_share:   Optional[float] = None  # if omitted → fetch live price
    notes:             Optional[str]   = None


class HoldingUpdate(BaseModel):
    notes: Optional[str] = None


class PaperBuyIn(BaseModel):
    symbol:            str
    investment_amount: Optional[float] = None   # dollars to invest
    shares:            Optional[float] = None   # or specify shares directly
    price_per_share:   Optional[float] = None   # manual override (skips live fetch)


class PaperSellIn(BaseModel):
    symbol:          str
    shares:          Optional[float] = None   # None = sell entire position
    price_per_share: Optional[float] = None   # manual override


# ── helpers ────────────────────────────────────────────────────────────────────

def _strip(doc: dict) -> dict:
    doc.pop("_id", None)
    return doc


async def _live_price(sym: str, client: httpx.AsyncClient) -> Optional[float]:
    try:
        r = await client.get(f"{DATA_SERVICE_URL}/market-data",
                             params={"symbol": sym}, timeout=REQUEST_TIMEOUT)
        if r.is_success:
            d = r.json()
            return d.get("price") or d.get("current_price")
    except Exception:
        pass
    return None


def _trading_days_elapsed(since_iso: str, now: datetime) -> int:
    """Count Mon–Fri trading days between scanned_at ISO string and now."""
    try:
        start = datetime.fromisoformat(since_iso)
        # strip tz for date arithmetic
        start_date = start.date() if hasattr(start, "date") else date.fromisoformat(since_iso[:10])
    except Exception:
        return 0
    end_date = now.date()
    count = 0
    cur = start_date
    while cur < end_date:
        if cur.weekday() < 5:   # Mon=0 … Fri=4
            count += 1
        cur += timedelta(days=1)
    return count


def _outcome_correct(decision: str, price_at_scan: float, price_now: float) -> bool:
    """True if the recommendation proved correct after N days."""
    if not price_at_scan or price_at_scan == 0:
        return False
    pct = (price_now - price_at_scan) / price_at_scan * 100
    if decision == "BUY":
        return pct > 1.0
    if decision == "SELL":
        return pct < -1.0
    return -2.0 <= pct <= 2.0   # HOLD


# ── scan logic ──────────────────────────────────────────────────────────────────

def _reasoning(symbol: str, decision: str, md: dict, news: dict) -> str:
    parts = []
    price     = md.get("price") or md.get("current_price")
    change    = md.get("change_pct") or 0.0
    rsi       = md.get("rsi")
    macd      = md.get("macd")
    macd_sig  = md.get("macd_signal")
    bb_pct_b  = md.get("bb_pct_b")
    stoch_k   = md.get("stoch_k")
    vol_ratio = md.get("volume_ratio") or 1.0

    if price is not None:
        parts.append(f"{symbol} @ ${price:.2f} ({'+' if change >= 0 else ''}{change:.2f}%)")
    else:
        parts.append(f"{symbol} (price N/A)")

    if rsi is not None:
        tag = "oversold" if rsi < 30 else "overbought" if rsi > 70 else "neutral"
        parts.append(f"RSI={rsi:.1f} ({tag})")

    if macd is not None and macd_sig is not None:
        parts.append(f"MACD {'bullish' if macd > macd_sig else 'bearish'} crossover")

    if bb_pct_b is not None:
        if bb_pct_b < 0.1:   parts.append(f"BB %B={bb_pct_b:.2f} (near lower band)")
        elif bb_pct_b > 0.9: parts.append(f"BB %B={bb_pct_b:.2f} (near upper band)")

    if stoch_k is not None:
        if stoch_k < 20:   parts.append(f"StochRSI={stoch_k:.1f} (oversold)")
        elif stoch_k > 80: parts.append(f"StochRSI={stoch_k:.1f} (overbought)")

    if vol_ratio >= 1.5:  parts.append(f"Volume {vol_ratio:.1f}× (strong)")
    elif vol_ratio < 0.7: parts.append(f"Volume {vol_ratio:.1f}× (weak)")

    sentiment = news.get("sentiment_score", 0)
    headline  = news.get("top_headline") or (news.get("headlines") or [None])[0]
    if headline:
        tone = "positive" if sentiment > 0.05 else "negative" if sentiment < -0.05 else "neutral"
        parts.append(f'News {tone} ({sentiment:+.2f}): "{headline[:60]}"')

    parts.append(f"→ {decision}")
    return " | ".join(parts)


async def scan_symbol(symbol: str, scan_type: str, client: httpx.AsyncClient) -> dict:
    now_utc = datetime.now(timezone.utc)
    report: dict = {
        "symbol":         symbol.upper(),
        "scan_type":      scan_type,
        "scanned_at":     now_utc.isoformat(),
        "scanned_date":   now_utc.date().isoformat(),
        "decision":       None, "confidence":     None,
        "current_price":  None, "change_pct":     None,
        "rsi":            None, "macd":           None,
        "macd_signal":    None, "bb_pct_b":       None,
        "stoch_k":        None, "volume_ratio":   None,
        "atr":            None, "reasoning":      None,
        "news_headline":  None, "news_sentiment": None,
        "stop_loss":      None, "take_profit":    None,
        "risk_reward":    None, "backtest_grade": None,
        "backtest_wr":    None, "error":          None,
    }
    try:
        md_r = await client.get(f"{DATA_SERVICE_URL}/market-data",
                                params={"symbol": symbol}, timeout=REQUEST_TIMEOUT)
        if not md_r.is_success:
            raise RuntimeError(f"data-service {md_r.status_code}")
        md = md_r.json()
        report.update({
            "current_price": md.get("price") or md.get("current_price"),
            "change_pct":    md.get("change_pct"),
            "rsi":           md.get("rsi"),
            "macd":          md.get("macd"),
            "macd_signal":   md.get("macd_signal"),
            "bb_pct_b":      md.get("bb_pct_b"),
            "stoch_k":       md.get("stoch_k"),
            "volume_ratio":  md.get("volume_ratio"),
            "atr":           md.get("atr"),
        })

        news: dict = {}
        try:
            nr = await client.post(f"{NEWS_AGENT_URL}/analyze",
                                   json={"symbol": symbol}, timeout=REQUEST_TIMEOUT)
            if nr.is_success:
                news = nr.json()
        except Exception:
            pass
        report["news_sentiment"] = news.get("sentiment_score")
        headlines = news.get("headlines", [])
        report["news_headline"] = headlines[0] if headlines else None

        dr = await client.get(f"{ORCHESTRATOR_URL}/decide",
                               params={"symbol": symbol, "portfolio_value": PORTFOLIO_VALUE},
                               timeout=REQUEST_TIMEOUT)
        if not dr.is_success:
            raise RuntimeError(f"orchestrator {dr.status_code}")
        dec = dr.json()
        decision = dec.get("decision", "HOLD")
        report["decision"]   = decision
        report["confidence"] = dec.get("confidence", 0.5)

        ts = dec.get("trade_setup") or {}
        is_buy = decision == "BUY"
        report["stop_loss"]   = ts.get("stop_loss_buy"   if is_buy else "stop_loss_sell")
        report["take_profit"] = ts.get("take_profit_buy" if is_buy else "take_profit_sell")
        report["risk_reward"] = ts.get("risk_reward_ratio")

        bt = dec.get("backtest") or {}
        report["backtest_grade"] = bt.get("grade")
        report["backtest_wr"]    = bt.get("win_rate_pct")
        report["reasoning"]      = _reasoning(symbol, decision, md, news)

    except Exception as exc:
        log.error("scan_symbol(%s) failed: %s", symbol, exc)
        report["error"]    = str(exc)
        report["decision"] = "HOLD"

    return report


async def resolve_outcomes():
    """Daily job: for each unresolved report, resolve whichever timeframes are due."""
    now = datetime.now(timezone.utc)
    log.info("resolve_outcomes: starting at %s", now.isoformat())

    # Find reports not yet fully resolved that have a usable scan price
    cursor = mdb().reports.find(
        {
            "decision":       {"$in": ["BUY", "SELL", "HOLD"]},
            "current_price":  {"$ne": None},
            "outcome_resolved_at": {"$exists": False},
        },
        {
            "_id": 1, "symbol": 1, "scanned_at": 1,
            "decision": 1, "current_price": 1,
            "outcome_5d_correct":  1,
            "outcome_10d_correct": 1,
            "outcome_21d_correct": 1,
            "outcome_63d_correct": 1,
        },
    )
    reports = await cursor.to_list(None)
    if not reports:
        log.info("resolve_outcomes: nothing to resolve"); return

    # Which symbols need a current price?
    symbols_needed: set = set()
    for r in reports:
        elapsed = _trading_days_elapsed(r["scanned_at"], now)
        for tf, days in TIMEFRAMES.items():
            if elapsed >= days and r.get(f"outcome_{tf}_correct") is None:
                symbols_needed.add(r["symbol"])
                break

    if not symbols_needed:
        log.info("resolve_outcomes: no timeframes due yet"); return

    symbol_prices: dict[str, Optional[float]] = {}
    async with httpx.AsyncClient() as client:
        for sym in symbols_needed:
            symbol_prices[sym] = await _live_price(sym, client)

    resolved = 0
    for r in reports:
        elapsed   = _trading_days_elapsed(r["scanned_at"], now)
        scan_price = r.get("current_price")
        decision   = r.get("decision")
        sym        = r["symbol"]
        price_now  = symbol_prices.get(sym)

        updates: dict = {}
        for tf, days in TIMEFRAMES.items():
            if elapsed >= days and r.get(f"outcome_{tf}_correct") is None:
                if price_now and scan_price:
                    pct     = round((price_now - scan_price) / scan_price * 100, 2)
                    correct = _outcome_correct(decision, scan_price, price_now)
                    updates[f"outcome_{tf}_price"]   = round(price_now, 4)
                    updates[f"outcome_{tf}_pct"]     = pct
                    updates[f"outcome_{tf}_correct"] = correct

        # Once 63d window resolves, mark the report fully resolved
        all_63_done = (
            updates.get("outcome_63d_correct") is not None
            or r.get("outcome_63d_correct") is not None
        )
        if all_63_done and elapsed >= 63:
            updates["outcome_resolved_at"] = now.isoformat()

        if updates:
            await mdb().reports.update_one({"_id": r["_id"]}, {"$set": updates})
            resolved += 1

    log.info("resolve_outcomes: updated %d reports", resolved)


async def run_portfolio_scan(scan_type: str):
    log.info("Starting %s scan", scan_type)
    holdings = await mdb().holdings.find({}, {"symbol": 1}).to_list(None)
    symbols  = [h["symbol"] for h in holdings]
    if not symbols:
        log.info("Portfolio empty — skipping"); return

    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(
            *[scan_symbol(s, scan_type, client) for s in symbols],
            return_exceptions=True,
        )

    saved = 0
    for r in results:
        if isinstance(r, Exception):
            log.error("scan exception: %s", r); continue
        await mdb().reports.insert_one(r)
        saved += 1
    log.info("%s scan done — %d reports", scan_type, saved)


# ── scheduler + lifespan ───────────────────────────────────────────────────────
scheduler = AsyncIOScheduler(timezone="UTC")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mongo_client
    mongo_client = AsyncIOMotorClient(MONGO_URI)
    await mdb().holdings.create_index("symbol", unique=True)
    await mdb().reports.create_index([("symbol", 1), ("scanned_at", -1)])
    await mdb().reports.create_index("scanned_date")
    # Paper trading
    await mdb().paper_positions.create_index("symbol", unique=True)
    await mdb().paper_trades.create_index([("timestamp", -1)])
    if not await mdb().paper_account.find_one({}):
        _now = datetime.now(timezone.utc).isoformat()
        await mdb().paper_account.insert_one({
            "initial_balance": 5000.0, "balance": 5000.0,
            "created_at": _now, "updated_at": _now,
        })
    log.info("MongoDB connected at %s, db=%s", MONGO_URI, DB_NAME)

    scheduler.add_job(run_portfolio_scan, CronTrigger(hour=13, minute=0),
                      args=["pre_market"],  id="pre_market",  replace_existing=True)
    scheduler.add_job(run_portfolio_scan, CronTrigger(hour=21, minute=30),
                      args=["post_market"], id="post_market", replace_existing=True)
    scheduler.add_job(resolve_outcomes,   CronTrigger(hour=22, minute=0),
                      id="resolve_outcomes", replace_existing=True)
    scheduler.start()
    log.info("Scheduler ready — 13:00/21:30 UTC scans, 22:00 UTC outcome resolution")
    yield
    scheduler.shutdown(wait=False)
    mongo_client.close()


app = FastAPI(title="Portfolio Service", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    h = await mdb().holdings.count_documents({})
    r = await mdb().reports.count_documents({})
    jobs = [{"id": j.id, "next_run": str(j.next_run_time)} for j in scheduler.get_jobs()]
    return {"status": "ok", "version": "2.0.0", "holdings": h, "reports": r,
            "db": DB_NAME, "scheduled_jobs": jobs}


# ── portfolio: add / accumulate purchase ──────────────────────────────────────

@app.post("/portfolio/purchase", status_code=201)
async def add_purchase(p: PurchaseIn):
    sym = p.symbol.strip().upper()
    if not sym or not sym.replace(".", "").isalpha() or len(sym) > 6:
        raise HTTPException(400, "Invalid symbol")
    if p.investment_amount <= 0:
        raise HTTPException(400, "investment_amount must be > 0")

    # resolve price
    price = p.price_per_share
    if not price or price <= 0:
        async with httpx.AsyncClient() as client:
            price = await _live_price(sym, client)
        if not price:
            raise HTTPException(503, f"Cannot fetch current price for {sym}. "
                                     f"Provide price_per_share manually.")

    shares = p.investment_amount / price
    now    = datetime.now(timezone.utc).isoformat()
    purchase_entry = {
        "date":              now,
        "investment_amount": round(p.investment_amount, 4),
        "price_per_share":   round(price, 4),
        "shares":            round(shares, 6),
        "notes":             p.notes,
    }

    existing = await mdb().holdings.find_one({"symbol": sym})

    if existing is None:
        doc = {
            "symbol":         sym,
            "total_shares":   round(shares, 6),
            "total_invested": round(p.investment_amount, 4),
            "avg_cost":       round(price, 4),
            "purchases":      [purchase_entry],
            "notes":          p.notes,
            "created_at":     now,
            "updated_at":     now,
        }
        await mdb().holdings.insert_one(doc)
    else:
        new_ti     = existing["total_invested"] + p.investment_amount
        new_ts     = existing["total_shares"]   + shares
        new_avg    = new_ti / new_ts
        await mdb().holdings.update_one(
            {"symbol": sym},
            {"$set":  {"total_shares":   round(new_ts, 6),
                        "total_invested": round(new_ti, 4),
                        "avg_cost":       round(new_avg, 4),
                        "updated_at":     now},
             "$push": {"purchases": purchase_entry}},
        )

    result = await mdb().holdings.find_one({"symbol": sym})
    return _strip(result)


# ── portfolio: list all holdings ──────────────────────────────────────────────

@app.get("/portfolio")
async def list_holdings():
    docs = await mdb().holdings.find({}, {"_id": 0}).to_list(None)
    return docs


# ── portfolio: full P&L summary ───────────────────────────────────────────────

@app.get("/portfolio/summary")
async def portfolio_summary():
    holdings = await mdb().holdings.find({}, {"_id": 0}).to_list(None)
    if not holdings:
        return {"stocks": [], "total_invested": 0.0,
                "total_current_value": None, "total_pnl": None, "total_pnl_pct": None}

    result        = []
    total_invest  = 0.0
    total_current = 0.0
    has_prices    = False

    for h in holdings:
        sym = h["symbol"]
        ti  = h["total_invested"]
        ts  = h["total_shares"]

        latest = await mdb().reports.find_one(
            {"symbol": sym, "current_price": {"$ne": None}},
            sort=[("scanned_at", -1)],
        )

        cp    = latest["current_price"] if latest else None
        cv    = round(ts * cp, 2) if cp is not None else None
        pnl   = round(cv - ti, 2) if cv is not None else None
        pnl_p = round(pnl / ti * 100, 2) if (ti and pnl is not None) else None

        # Only include in totals when we actually have a current price
        if cv is not None:
            total_invest  += ti
            total_current += cv
            has_prices = True

        result.append({
            "symbol":          sym,
            "total_shares":    round(ts, 6),
            "total_invested":  round(ti, 2),
            "avg_cost":        h["avg_cost"],
            "purchases_count": len(h.get("purchases", [])),
            "current_price":   round(cp, 2)  if cp  is not None else None,
            "current_value":   cv,
            "pnl":             pnl,
            "pnl_pct":         pnl_p,
            "last_decision":   latest["decision"]   if latest else None,
            "last_confidence": latest["confidence"] if latest else None,
            "last_scanned":    latest["scanned_at"] if latest else None,
            "notes":           h.get("notes"),
        })

    total_pnl   = round(total_current - total_invest, 2) if has_prices else None
    total_pnl_p = round(total_pnl / total_invest * 100, 2) if (total_invest and total_pnl is not None) else None

    return {
        "stocks":              result,
        "total_invested":      round(total_invest, 2),
        "total_current_value": round(total_current, 2) if has_prices else None,
        "total_pnl":           total_pnl,
        "total_pnl_pct":       total_pnl_p,
    }


# ── portfolio: purchases history for one symbol ───────────────────────────────

@app.get("/portfolio/{symbol}/purchases")
async def get_purchases(symbol: str):
    doc = await mdb().holdings.find_one({"symbol": symbol.upper()}, {"_id": 0})
    if not doc:
        raise HTTPException(404, f"{symbol.upper()} not found")
    return doc


# ── portfolio: undo last purchase ─────────────────────────────────────────────

@app.delete("/portfolio/{symbol}/purchase/last")
async def undo_last_purchase(symbol: str):
    sym = symbol.upper()
    doc = await mdb().holdings.find_one({"symbol": sym})
    if not doc:
        raise HTTPException(404, f"{sym} not found")
    purchases = doc.get("purchases", [])
    if not purchases:
        raise HTTPException(400, "No purchases to undo")

    removed   = purchases[-1]
    remaining = purchases[:-1]

    if not remaining:
        await mdb().holdings.delete_one({"symbol": sym})
        return {"removed": removed, "holding_deleted": True}

    new_ti  = sum(x["investment_amount"] for x in remaining)
    new_ts  = sum(x["shares"]            for x in remaining)
    new_avg = new_ti / new_ts
    now     = datetime.now(timezone.utc).isoformat()
    await mdb().holdings.update_one(
        {"symbol": sym},
        {"$set": {"purchases":      remaining,
                   "total_invested": round(new_ti, 4),
                   "total_shares":   round(new_ts, 6),
                   "avg_cost":       round(new_avg, 4),
                   "updated_at":     now}},
    )
    updated = await mdb().holdings.find_one({"symbol": sym}, {"_id": 0})
    return {"removed": removed, "updated": updated}


# ── portfolio: delete entire holding ─────────────────────────────────────────

@app.delete("/portfolio/{symbol}", status_code=204)
async def delete_holding(symbol: str):
    res = await mdb().holdings.delete_one({"symbol": symbol.upper()})
    if res.deleted_count == 0:
        raise HTTPException(404, f"{symbol.upper()} not found")


# ── portfolio: update notes ───────────────────────────────────────────────────

@app.patch("/portfolio/{symbol}")
async def update_notes(symbol: str, body: HoldingUpdate):
    sym = symbol.upper()
    doc = await mdb().holdings.find_one({"symbol": sym})
    if not doc:
        raise HTTPException(404, f"{sym} not found")
    await mdb().holdings.update_one(
        {"symbol": sym},
        {"$set": {"notes": body.notes,
                   "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    return await mdb().holdings.find_one({"symbol": sym}, {"_id": 0})


# ── scan: manual trigger ──────────────────────────────────────────────────────

@app.post("/scan")
async def manual_scan(scan_type: str = "manual"):
    asyncio.create_task(run_portfolio_scan(scan_type))
    return {"status": "scan_started", "scan_type": scan_type}


# ── reports: list + filter ────────────────────────────────────────────────────

@app.get("/reports")
async def list_reports(symbol: Optional[str] = None, scan_type: Optional[str] = None,
                        limit: int = 100, offset: int = 0):
    q: dict = {}
    if symbol:    q["symbol"]    = symbol.upper()
    if scan_type: q["scan_type"] = scan_type
    cursor = mdb().reports.find(q, {"_id": 0}).sort("scanned_at", -1).skip(offset).limit(limit)
    return await cursor.to_list(None)


@app.get("/reports/{symbol}")
async def symbol_reports(symbol: str, limit: int = 60):
    cursor = mdb().reports.find(
        {"symbol": symbol.upper()}, {"_id": 0}
    ).sort("scanned_at", -1).limit(limit)
    return await cursor.to_list(None)


# ── reports: delete ───────────────────────────────────────────────────────────

@app.delete("/reports/delete/all")
async def del_all():
    r = await mdb().reports.delete_many({})
    return {"deleted": r.deleted_count}


@app.delete("/reports/delete/by-date")
async def del_by_date(date_str: str, symbol: Optional[str] = None):
    q: dict = {"scanned_date": date_str}
    if symbol: q["symbol"] = symbol.upper()
    r = await mdb().reports.delete_many(q)
    return {"deleted": r.deleted_count, "date": date_str}


@app.delete("/reports/delete/by-week")
async def del_by_week(week_start: str, symbol: Optional[str] = None):
    try:    start = date.fromisoformat(week_start)
    except ValueError: raise HTTPException(400, "week_start must be YYYY-MM-DD")
    end = (start + timedelta(days=6)).isoformat()
    q: dict = {"scanned_date": {"$gte": week_start, "$lte": end}}
    if symbol: q["symbol"] = symbol.upper()
    r = await mdb().reports.delete_many(q)
    return {"deleted": r.deleted_count, "week": f"{week_start} – {end}"}


@app.delete("/reports/delete/by-month")
async def del_by_month(year: int, month: int, symbol: Optional[str] = None):
    prefix = f"{year:04d}-{month:02d}"
    q: dict = {"scanned_date": {"$regex": f"^{prefix}"}}
    if symbol: q["symbol"] = symbol.upper()
    r = await mdb().reports.delete_many(q)
    return {"deleted": r.deleted_count, "month": prefix}


@app.delete("/reports/delete/by-symbol")
async def del_by_symbol(symbol: str):
    r = await mdb().reports.delete_many({"symbol": symbol.upper()})
    return {"deleted": r.deleted_count}


@app.delete("/reports/delete/by-session")
async def del_by_session(session_prefix: str):
    """Delete all reports from one scan session (session_prefix = first 16 chars of scanned_at)."""
    r = await mdb().reports.delete_many(
        {"scanned_at": {"$regex": f"^{session_prefix}"}}
    )
    return {"deleted": r.deleted_count, "session": session_prefix}


@app.delete("/reports/delete/oldest-session")
async def del_oldest_session():
    """Find the oldest scan session and delete all its reports."""
    oldest = await mdb().reports.find_one({}, sort=[("scanned_at", 1)])
    if not oldest:
        raise HTTPException(404, "No reports found")
    prefix = oldest["scanned_at"][:16]   # YYYY-MM-DDTHH:MM
    r = await mdb().reports.delete_many(
        {"scanned_at": {"$regex": f"^{prefix}"}}
    )
    return {"deleted": r.deleted_count, "session": prefix}


# ── next scheduled scans ──────────────────────────────────────────────────────

@app.get("/next-scans")
def next_scans():
    return {j.id: str(j.next_run_time) for j in scheduler.get_jobs()}


# ── paper trading ─────────────────────────────────────────────────────────────

PAPER_INITIAL_BALANCE = 5000.0


async def _paper_acct():
    """Return the paper account document."""
    doc = await mdb().paper_account.find_one({})
    if not doc:
        raise HTTPException(500, "Paper account not initialised")
    return doc


@app.get("/paper/account")
async def paper_account_summary():
    """Full account snapshot: cash, positions, P&L."""
    acct      = await _paper_acct()
    positions = await mdb().paper_positions.find({}, {"_id": 0}).to_list(None)

    total_invested  = 0.0
    total_current   = 0.0
    has_prices      = False
    result_positions = []

    async with httpx.AsyncClient() as client:
     for pos in positions:
        sym    = pos["symbol"]
        shares = pos["shares"]
        avg    = pos["avg_cost"]
        ti     = pos["total_invested"]

        # latest price from reports; fallback to live data service
        latest = await mdb().reports.find_one(
            {"symbol": sym, "current_price": {"$ne": None}},
            sort=[("scanned_at", -1)],
        )
        cp = latest["current_price"] if latest else None
        if cp is None:
            cp = await _live_price(sym, client)
        cv = round(shares * cp, 2) if cp is not None else None
        upnl   = round(cv - ti, 2) if cv is not None else None
        upnl_p = round(upnl / ti * 100, 2) if (upnl is not None and ti) else None

        if cv is not None:
            total_invested += ti
            total_current  += cv
            has_prices = True

        result_positions.append({
            "symbol":            sym,
            "shares":            round(shares, 6),
            "avg_cost":          round(avg, 4),
            "total_invested":    round(ti, 2),
            "current_price":     cp,
            "current_value":     cv,
            "unrealized_pnl":    upnl,
            "unrealized_pnl_pct": upnl_p,
        })

    cash         = acct["balance"]
    total_value  = round(cash + total_current, 2)
    initial      = acct["initial_balance"]
    total_pnl    = round(total_value - initial, 2)
    total_pnl_p  = round(total_pnl / initial * 100, 2)

    # Sum of realised P&L from closed trades
    agg = mdb().paper_trades.aggregate([
        {"$match": {"type": "SELL", "pnl": {"$exists": True}}},
        {"$group": {"_id": None, "total": {"$sum": "$pnl"}}},
    ])
    realised_docs = await agg.to_list(None)
    realized_pnl  = round(realised_docs[0]["total"], 2) if realised_docs else 0.0

    return {
        "initial_balance":      initial,
        "cash_balance":         cash,
        "total_invested":       round(total_invested, 2),
        "total_current_value":  round(total_current, 2) if has_prices else None,
        "total_portfolio_value": total_value,
        "total_pnl":            total_pnl,
        "total_pnl_pct":        total_pnl_p,
        "realized_pnl":         realized_pnl,
        "positions":            result_positions,
    }


@app.post("/paper/buy", status_code=201)
async def paper_buy(p: PaperBuyIn):
    sym = p.symbol.strip().upper()
    if not sym or len(sym) > 6:
        raise HTTPException(400, "Invalid symbol")

    # Resolve price
    price = p.price_per_share
    if not price or price <= 0:
        async with httpx.AsyncClient() as client:
            price = await _live_price(sym, client)
        if not price:
            raise HTTPException(503, f"Cannot fetch price for {sym}. "
                                     "Provide price_per_share manually.")

    # Resolve shares / amount
    if p.shares and p.shares > 0:
        shares     = p.shares
        total_cost = round(shares * price, 4)
    elif p.investment_amount and p.investment_amount > 0:
        shares     = p.investment_amount / price
        total_cost = round(p.investment_amount, 4)
    else:
        raise HTTPException(400, "Provide investment_amount or shares")

    acct = await _paper_acct()
    if acct["balance"] < total_cost:
        raise HTTPException(400,
            f"Insufficient cash: ${acct['balance']:.2f} available, "
            f"${total_cost:.2f} needed")

    now = datetime.now(timezone.utc).isoformat()
    balance_before = acct["balance"]
    balance_after  = round(balance_before - total_cost, 4)

    await mdb().paper_account.update_one(
        {"_id": acct["_id"]},
        {"$set": {"balance": balance_after, "updated_at": now}},
    )

    existing = await mdb().paper_positions.find_one({"symbol": sym})
    if existing:
        new_ti  = existing["total_invested"] + total_cost
        new_ts  = existing["shares"] + shares
        await mdb().paper_positions.update_one(
            {"symbol": sym},
            {"$set": {"shares": round(new_ts, 6),
                       "total_invested": round(new_ti, 4),
                       "avg_cost":       round(new_ti / new_ts, 4),
                       "updated_at":     now}},
        )
    else:
        await mdb().paper_positions.insert_one({
            "symbol": sym, "shares": round(shares, 6),
            "avg_cost": round(price, 4), "total_invested": round(total_cost, 4),
            "created_at": now, "updated_at": now,
        })

    await mdb().paper_trades.insert_one({
        "type": "BUY", "symbol": sym,
        "shares": round(shares, 6), "price": round(price, 4),
        "total": round(total_cost, 4),
        "balance_before": balance_before, "balance_after": balance_after,
        "timestamp": now,
    })
    return {"status": "bought", "symbol": sym, "shares": round(shares, 6),
            "price": round(price, 4), "total_cost": round(total_cost, 4),
            "cash_remaining": balance_after}


@app.post("/paper/sell")
async def paper_sell(p: PaperSellIn):
    sym = p.symbol.strip().upper()
    pos = await mdb().paper_positions.find_one({"symbol": sym})
    if not pos:
        raise HTTPException(404, f"No open position in {sym}")

    shares_to_sell = p.shares if (p.shares and p.shares > 0) else pos["shares"]
    if shares_to_sell > pos["shares"] + 1e-6:
        raise HTTPException(400,
            f"Only {pos['shares']:.6f} shares held, cannot sell {shares_to_sell:.6f}")

    price = p.price_per_share
    if not price or price <= 0:
        async with httpx.AsyncClient() as client:
            price = await _live_price(sym, client)
        if not price:
            raise HTTPException(503, f"Cannot fetch price for {sym}. "
                                     "Provide price_per_share manually.")

    proceeds   = round(shares_to_sell * price, 4)
    cost_basis = round(shares_to_sell * pos["avg_cost"], 4)
    pnl        = round(proceeds - cost_basis, 4)
    pnl_pct    = round(pnl / cost_basis * 100, 2) if cost_basis else 0.0

    now            = datetime.now(timezone.utc).isoformat()
    acct           = await _paper_acct()
    balance_before = acct["balance"]
    balance_after  = round(balance_before + proceeds, 4)

    await mdb().paper_account.update_one(
        {"_id": acct["_id"]},
        {"$set": {"balance": balance_after, "updated_at": now}},
    )

    remaining = round(pos["shares"] - shares_to_sell, 6)
    if remaining < 1e-6:
        await mdb().paper_positions.delete_one({"symbol": sym})
    else:
        await mdb().paper_positions.update_one(
            {"symbol": sym},
            {"$set": {"shares":          remaining,
                       "total_invested":  round(remaining * pos["avg_cost"], 4),
                       "updated_at":      now}},
        )

    await mdb().paper_trades.insert_one({
        "type": "SELL", "symbol": sym,
        "shares": round(shares_to_sell, 6), "price": round(price, 4),
        "total": proceeds, "cost_basis": cost_basis,
        "pnl": pnl, "pnl_pct": pnl_pct,
        "balance_before": balance_before, "balance_after": balance_after,
        "timestamp": now,
    })
    return {"status": "sold", "symbol": sym,
            "shares": round(shares_to_sell, 6), "price": round(price, 4),
            "proceeds": proceeds, "cost_basis": cost_basis,
            "pnl": pnl, "pnl_pct": pnl_pct, "cash_balance": balance_after}


@app.get("/paper/trades")
async def paper_trades(symbol: Optional[str] = None, limit: int = 200):
    q: dict = {}
    if symbol:
        q["symbol"] = symbol.upper()
    cursor = mdb().paper_trades.find(q, {"_id": 0}).sort("timestamp", -1).limit(limit)
    return await cursor.to_list(None)


@app.post("/paper/reset")
async def paper_reset():
    """Reset account to $5,000 and clear all positions + trade history."""
    now = datetime.now(timezone.utc).isoformat()
    await mdb().paper_account.update_one(
        {}, {"$set": {"balance": PAPER_INITIAL_BALANCE, "updated_at": now}},
    )
    await mdb().paper_positions.delete_many({})
    result = await mdb().paper_trades.delete_many({})
    return {"status": "reset", "balance": PAPER_INITIAL_BALANCE,
            "trades_cleared": result.deleted_count}


# ── prediction accuracy ────────────────────────────────────────────────────────

@app.post("/accuracy/resolve")
async def trigger_resolve():
    """Manually trigger outcome resolution (runs async in background)."""
    asyncio.create_task(resolve_outcomes())
    return {"status": "resolution_started"}


@app.get("/accuracy")
async def get_accuracy():
    """Prediction accuracy statistics across all resolved outcomes."""
    cursor = mdb().reports.find(
        {"$or": [
            {"outcome_5d_correct":  {"$exists": True, "$ne": None}},
            {"outcome_10d_correct": {"$exists": True, "$ne": None}},
            {"outcome_21d_correct": {"$exists": True, "$ne": None}},
            {"outcome_63d_correct": {"$exists": True, "$ne": None}},
        ]},
        {
            "_id": 0,
            "symbol": 1, "decision": 1, "confidence": 1, "scanned_at": 1,
            "current_price": 1, "reasoning": 1,
            "outcome_5d_price":   1, "outcome_5d_pct":   1, "outcome_5d_correct":  1,
            "outcome_10d_price":  1, "outcome_10d_pct":  1, "outcome_10d_correct": 1,
            "outcome_21d_price":  1, "outcome_21d_pct":  1, "outcome_21d_correct": 1,
            "outcome_63d_price":  1, "outcome_63d_pct":  1, "outcome_63d_correct": 1,
            "outcome_resolved_at": 1,
        },
    )
    reports = await cursor.to_list(None)

    def _acc(items: list, key: str) -> dict:
        vals = [r[key] for r in items if r.get(key) is not None]
        if not vals:
            return {"total": 0, "correct": 0, "pct": None}
        c = sum(1 for v in vals if v)
        return {"total": len(vals), "correct": c, "pct": round(c / len(vals) * 100, 1)}

    overall   = {tf: _acc(reports, f"outcome_{tf}_correct") for tf in TIMEFRAMES}

    by_signal: dict = {}
    for sig in ("BUY", "SELL", "HOLD"):
        sig_r = [r for r in reports if r.get("decision") == sig]
        by_signal[sig] = {tf: _acc(sig_r, f"outcome_{tf}_correct") for tf in TIMEFRAMES}

    symbols = sorted({r["symbol"] for r in reports})
    by_symbol: dict = {}
    for sym in symbols:
        sym_r = [r for r in reports if r["symbol"] == sym]
        by_symbol[sym] = {tf: _acc(sym_r, f"outcome_{tf}_correct") for tf in TIMEFRAMES}

    # Confidence calibration: split into low/mid/high bands
    calibration: dict = {}
    for band, (lo, hi) in {"low (0–40%)": (0, 0.4), "mid (40–65%)": (0.4, 0.65), "high (65%+)": (0.65, 1.01)}.items():
        band_r = [r for r in reports if r.get("confidence") is not None and lo <= r["confidence"] < hi]
        calibration[band] = {tf: _acc(band_r, f"outcome_{tf}_correct") for tf in TIMEFRAMES}

    recent = sorted(reports, key=lambda r: r.get("scanned_at", ""), reverse=True)[:100]

    return {
        "total_resolved": len(reports),
        "overall":        overall,
        "by_signal":      by_signal,
        "by_symbol":      by_symbol,
        "calibration":    calibration,
        "recent_resolved": recent,
    }
