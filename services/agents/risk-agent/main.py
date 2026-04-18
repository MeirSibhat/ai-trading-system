from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Risk Agent", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Realistic large-cap daily std dev thresholds
HIGH_VOLATILITY    = 0.020  # 2% daily
EXTREME_VOLATILITY = 0.035  # 3.5% daily

SYMBOL_RISK_PROFILE: dict[str, str] = {
    "AAPL": "low",
    "MSFT": "low",
    "GOOGL": "medium",
    "AMZN": "medium",
    "META": "medium",
    "NFLX": "medium",
    "TSLA": "high",
    "NVDA": "high",
}

# ATR multipliers for stop loss and take profit
SL_ATR_MULT = 1.8   # stop loss = entry ± 1.8 × ATR
TP_ATR_MULT = 3.5   # take profit = entry ± 3.5 × ATR  (R:R ≈ 1:2)
PORTFOLIO_RISK_PCT = 0.02  # risk 2% of portfolio per trade


class AnalyzeRequest(BaseModel):
    symbol: str
    volatility: Optional[float] = None
    price: Optional[float] = None
    rsi: Optional[float] = None
    atr: Optional[float] = None
    volume_ratio: Optional[float] = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "risk-agent", "version": "2.0.0"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    symbol      = req.symbol.upper()
    volatility  = req.volatility if req.volatility is not None else 0.015
    rsi         = req.rsi        if req.rsi        is not None else 50.0
    price       = req.price      if req.price      is not None else 100.0
    atr         = req.atr

    risk_profile = SYMBOL_RISK_PROFILE.get(symbol, "medium")
    reasons = []
    confidence = 0.80  # starts high, reduced by risk factors

    # ── Volatility assessment ────────────────────────────────────────────────
    if volatility >= EXTREME_VOLATILITY:
        confidence -= 0.32
        reasons.append(f"Extreme volatility ({volatility:.2%}) – very high risk, reduce position")
    elif volatility >= HIGH_VOLATILITY:
        confidence -= 0.18
        reasons.append(f"High volatility ({volatility:.2%}) – elevated risk")
    else:
        reasons.append(f"Normal volatility ({volatility:.2%}) – acceptable risk level")

    # ── Symbol risk profile ──────────────────────────────────────────────────
    if risk_profile == "high":
        confidence -= 0.12
        reasons.append(f"{symbol} is a high-beta asset – larger swings expected")
    elif risk_profile == "medium":
        confidence -= 0.04
        reasons.append(f"{symbol} medium-risk – standard position sizing applies")
    else:
        reasons.append(f"{symbol} low-risk blue chip – stable price action")

    # ── RSI extremes (flag only) ─────────────────────────────────────────────
    if rsi >= 80:
        confidence -= 0.05
        reasons.append(f"RSI overbought ({rsi:.1f}) – watch for reversal")
    elif rsi <= 20:
        confidence -= 0.05
        reasons.append(f"RSI oversold ({rsi:.1f}) – watch for bounce")

    # ── Volume confirmation ──────────────────────────────────────────────────
    if req.volume_ratio is not None:
        if req.volume_ratio >= 1.5:
            reasons.append(f"High volume ({req.volume_ratio:.1f}x avg) – confirms move direction")
        elif req.volume_ratio < 0.6:
            confidence -= 0.05
            reasons.append(f"Low volume ({req.volume_ratio:.1f}x avg) – weak conviction")

    confidence = round(max(confidence, 0.10), 3)

    # ── Risk gate ────────────────────────────────────────────────────────────
    if confidence < 0.35:
        signal       = "HOLD"
        reason_summary = "Risk too high – HOLD recommended"
    elif confidence < 0.50:
        signal       = "HOLD"
        reason_summary = "Elevated risk – proceed with caution and small position"
    else:
        signal       = "HOLD"  # Risk agent modulates confidence only – signal from other agents
        reason_summary = "Risk acceptable"

    # ── Trade setup (ATR-based) ──────────────────────────────────────────────
    trade_setup = None
    if atr and price and atr > 0:
        sl_distance = round(atr * SL_ATR_MULT, 2)
        tp_distance = round(atr * TP_ATR_MULT, 2)
        risk_reward = round(tp_distance / sl_distance, 2)
        # Position size: risk 2% of portfolio per trade
        # shares = (portfolio * risk_pct) / sl_distance
        # As a % of portfolio: shares * price = (portfolio * risk_pct / sl_distance) * price
        pos_size_pct = round(min(PORTFOLIO_RISK_PCT / (sl_distance / price) * 100, 20.0), 1)

        trade_setup = {
            "entry_price":        round(price, 2),
            "stop_loss_buy":      round(price - sl_distance, 2),  # for BUY trade
            "take_profit_buy":    round(price + tp_distance, 2),  # for BUY trade
            "stop_loss_sell":     round(price + sl_distance, 2),  # for SELL/short trade
            "take_profit_sell":   round(price - tp_distance, 2),  # for SELL/short trade
            "sl_distance":        sl_distance,
            "tp_distance":        tp_distance,
            "risk_reward_ratio":  risk_reward,
            "suggested_position_pct": pos_size_pct,
            "atr":                round(atr, 4),
        }

    return {
        "signal":     signal,
        "confidence": confidence,
        "reason":     f"{reason_summary} | " + " | ".join(reasons),
        "agent":      "risk-agent",
        "risk_profile": risk_profile,
        "trade_setup":  trade_setup,
    }
