import os
import asyncio
import logging
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("orchestrator")

app = FastAPI(title="Orchestrator", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_SERVICE_URL     = os.getenv("DATA_SERVICE_URL",     "http://localhost:8001")
TECHNICAL_AGENT_URL  = os.getenv("TECHNICAL_AGENT_URL",  "http://localhost:8002")
NEWS_AGENT_URL       = os.getenv("NEWS_AGENT_URL",       "http://localhost:8003")
RISK_AGENT_URL       = os.getenv("RISK_AGENT_URL",       "http://localhost:8004")
BACKTEST_SERVICE_URL = os.getenv("BACKTEST_SERVICE_URL", "http://localhost:8005")

import re as _re
_SYMBOL_RE = _re.compile(r"^[A-Z]{1,5}$")

WEIGHTS = {
    "technical-agent": 0.50,
    "news-agent":      0.30,
    "risk-agent":      0.20,
}

SIGNAL_SCORE = {"BUY": 1.0, "HOLD": 0.0, "SELL": -1.0}


@app.get("/health")
def health():
    return {"status": "ok", "service": "orchestrator", "version": "2.0.0"}


@app.get("/decide")
async def decide(symbol: str):
    symbol = symbol.upper()
    if not _SYMBOL_RE.match(symbol):
        raise HTTPException(status_code=400, detail=f"Invalid symbol '{symbol}'. Use 1-5 uppercase letters.")

    async with httpx.AsyncClient(timeout=25.0) as client:

        # Step 1: Fetch market data
        try:
            data_resp = await client.get(
                f"{DATA_SERVICE_URL}/market-data", params={"symbol": symbol}
            )
            data_resp.raise_for_status()
            market_data = data_resp.json()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Data service error: {e}")

        # Step 2: Call all agents in parallel (each handles its own failures)
        tech_payload = {
            "symbol":         symbol,
            "price":          market_data["price"],
            "rsi":            market_data.get("rsi"),
            "ma_50":          market_data.get("ma_50"),
            "ma_200":         market_data.get("ma_200"),
            "volatility":     market_data.get("volatility"),
            "macd":           market_data.get("macd"),
            "macd_signal":    market_data.get("macd_signal"),
            "macd_histogram": market_data.get("macd_histogram"),
            "bb_upper":       market_data.get("bb_upper"),
            "bb_middle":      market_data.get("bb_middle"),
            "bb_lower":       market_data.get("bb_lower"),
            "bb_pct_b":       market_data.get("bb_pct_b"),
            "stoch_k":        market_data.get("stoch_k"),
            "stoch_d":        market_data.get("stoch_d"),
            "atr":            market_data.get("atr"),
            "volume_ratio":   market_data.get("volume_ratio"),
        }
        news_payload = {"symbol": symbol}
        risk_payload = {
            "symbol":       symbol,
            "volatility":   market_data.get("volatility"),
            "price":        market_data["price"],
            "rsi":          market_data.get("rsi"),
            "atr":          market_data.get("atr"),
            "volume_ratio": market_data.get("volume_ratio"),
        }

        tech_resp, news_resp, risk_resp = await _call_agents(
            client, tech_payload, news_payload, risk_payload
        )

        # Step 3: Fetch backtest (non-blocking, timeout 8s – don't fail if slow)
        backtest_data = None
        try:
            bt_resp = await asyncio.wait_for(
                client.get(f"{BACKTEST_SERVICE_URL}/backtest", params={"symbol": symbol}),
                timeout=8.0,
            )
            if bt_resp.status_code == 200:
                backtest_data = bt_resp.json()
        except Exception as e:
            logger.warning(f"Backtest service unavailable: {e}")

    # Step 4: Weighted scoring
    signals = [tech_resp, news_resp, risk_resp]
    weighted_score      = 0.0
    weighted_confidence = 0.0
    total_weight        = 0.0

    for sig in signals:
        agent      = sig.get("agent", "unknown")
        weight     = WEIGHTS.get(agent, 0.1)
        raw_signal = str(sig.get("signal", "HOLD")).upper().strip()
        sig["signal"] = raw_signal
        signal_val = SIGNAL_SCORE.get(raw_signal, 0.0)
        conf       = float(sig.get("confidence", 0.5))

        weighted_score      += signal_val * conf * weight
        weighted_confidence += conf * weight
        total_weight        += weight

    final_score      = round(weighted_score / total_weight, 4)       if total_weight > 0 else 0.0
    final_confidence = round(weighted_confidence / total_weight, 3)  if total_weight > 0 else 0.5

    # Adjust confidence based on backtest quality
    if backtest_data and not backtest_data.get("error"):
        wr = backtest_data.get("win_rate", 0.5)
        pf = backtest_data.get("profit_factor", 1.0)
        if wr >= 0.60 and pf >= 1.4:
            final_confidence = min(final_confidence * 1.08, 0.95)
        elif wr < 0.45 or pf < 0.85:
            final_confidence = final_confidence * 0.88

    # Step 5: Final decision
    if final_score > 0.22:
        decision = "BUY"
    elif final_score < -0.22:
        decision = "SELL"
    else:
        decision = "HOLD"

    # Build explanation
    signal_summary = ", ".join(
        f"{s['agent'].replace('-agent', '').title()}={s['signal']}({s.get('confidence', 0):.2f})"
        for s in signals
    )
    explanation = f"{signal_summary} → score={final_score:.3f}"

    # Trade setup from risk agent
    trade_setup = risk_resp.get("trade_setup")

    # Key market indicators for frontend
    market_summary = {
        "price":          market_data["price"],
        "change_pct":     market_data.get("change_pct"),
        "rsi":            market_data.get("rsi"),
        "ma_50":          market_data.get("ma_50"),
        "ma_200":         market_data.get("ma_200"),
        "volatility":     market_data.get("volatility"),
        "macd":           market_data.get("macd"),
        "macd_signal":    market_data.get("macd_signal"),
        "macd_histogram": market_data.get("macd_histogram"),
        "bb_upper":       market_data.get("bb_upper"),
        "bb_middle":      market_data.get("bb_middle"),
        "bb_lower":       market_data.get("bb_lower"),
        "bb_pct_b":       market_data.get("bb_pct_b"),
        "stoch_k":        market_data.get("stoch_k"),
        "stoch_d":        market_data.get("stoch_d"),
        "atr":            market_data.get("atr"),
        "volume":         market_data.get("volume"),
        "volume_ratio":   market_data.get("volume_ratio"),
        "data_source":    market_data.get("data_source"),
        "history_days":   market_data.get("history_days"),
    }

    return {
        "symbol":      symbol,
        "decision":    decision,
        "confidence":  final_confidence,
        "score":       final_score,
        "explanation": explanation,
        "signals":     signals,
        "market_data": market_summary,
        "trade_setup": trade_setup,
        "backtest":    backtest_data,
    }


async def _call_agents(client, tech_payload, news_payload, risk_payload):
    async def call(url, payload, agent_name):
        try:
            resp = await client.post(f"{url}/analyze", json=payload)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning(f"Agent {agent_name} failed: {e}")
            return {
                "signal":     "HOLD",
                "confidence": 0.30,
                "reason":     f"{agent_name} unavailable: {e}",
                "agent":      agent_name,
                "error":      str(e),
            }

    return await asyncio.gather(
        call(TECHNICAL_AGENT_URL, tech_payload, "technical-agent"),
        call(NEWS_AGENT_URL,      news_payload, "news-agent"),
        call(RISK_AGENT_URL,      risk_payload, "risk-agent"),
    )
