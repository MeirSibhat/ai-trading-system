from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Technical Agent", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    symbol: str
    price: float
    rsi: Optional[float] = None
    ma_50: Optional[float] = None
    ma_200: Optional[float] = None
    volatility: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_pct_b: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None
    atr: Optional[float] = None
    volume_ratio: Optional[float] = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "technical-agent", "version": "2.0.0"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    signals = []  # list of (direction, weight, reason)
    # direction: +1=BUY, -1=SELL, 0=HOLD
    # weight: 0-1 importance

    price = req.price
    rsi   = req.rsi if req.rsi is not None else 50.0
    data_quality = req.rsi is not None  # False means we're using default RSI

    # ── 1. RSI ──────────────────────────────────────────────────────────────
    if rsi <= 20:
        signals.append((+1, 0.90, f"RSI={rsi:.1f} deeply oversold (≤20) – strong reversion signal"))
    elif rsi < 30:
        strength = 0.75 + (30 - rsi) / 10 * 0.14
        signals.append((+1, round(strength, 3), f"RSI={rsi:.1f} oversold (<30) – mean reversion likely"))
    elif rsi >= 80:
        signals.append((-1, 0.90, f"RSI={rsi:.1f} deeply overbought (≥80) – exhaustion signal"))
    elif rsi > 70:
        strength = 0.75 + (rsi - 70) / 10 * 0.14
        signals.append((-1, round(strength, 3), f"RSI={rsi:.1f} overbought (>70) – distribution likely"))
    elif rsi < 45:
        signals.append((+1, 0.52, f"RSI={rsi:.1f} mild oversold"))
    elif rsi > 55:
        signals.append((-1, 0.52, f"RSI={rsi:.1f} mild overbought"))
    else:
        signals.append((0, 0.45, f"RSI={rsi:.1f} neutral"))

    # ── 2. MACD ─────────────────────────────────────────────────────────────
    if req.macd is not None and req.macd_signal is not None:
        macd_diff = req.macd - req.macd_signal
        hist = req.macd_histogram or 0.0
        if req.macd > req.macd_signal and hist > 0:
            # MACD above signal + positive histogram = bullish momentum
            strength = min(0.55 + abs(macd_diff) / (abs(req.macd) + 0.001) * 0.3, 0.82)
            signals.append((+1, round(strength, 3), f"MACD={req.macd:.4f} crossed above signal – bullish momentum"))
        elif req.macd < req.macd_signal and hist < 0:
            strength = min(0.55 + abs(macd_diff) / (abs(req.macd) + 0.001) * 0.3, 0.82)
            signals.append((-1, round(strength, 3), f"MACD={req.macd:.4f} crossed below signal – bearish momentum"))
        else:
            signals.append((0, 0.40, f"MACD={req.macd:.4f} near signal – no clear direction"))

    # ── 3. Bollinger Bands ──────────────────────────────────────────────────
    if req.bb_pct_b is not None and req.bb_upper is not None:
        pct_b = req.bb_pct_b
        if pct_b <= 0.05:
            signals.append((+1, 0.80, f"Price at lower BB band (%B={pct_b:.2f}) – oversold squeeze"))
        elif pct_b <= 0.20:
            signals.append((+1, 0.60, f"Price near lower BB (%B={pct_b:.2f}) – potential bounce"))
        elif pct_b >= 0.95:
            signals.append((-1, 0.80, f"Price at upper BB band (%B={pct_b:.2f}) – overbought extension"))
        elif pct_b >= 0.80:
            signals.append((-1, 0.60, f"Price near upper BB (%B={pct_b:.2f}) – potential pullback"))
        else:
            signals.append((0, 0.35, f"Price inside BB (%B={pct_b:.2f}) – consolidating"))

    # ── 4. Stochastic RSI ───────────────────────────────────────────────────
    if req.stoch_k is not None and req.stoch_d is not None:
        k, d = req.stoch_k, req.stoch_d
        if k < 20 and d < 20:
            signals.append((+1, 0.72, f"StochRSI K={k:.1f} D={d:.1f} – oversold zone"))
        elif k > 80 and d > 80:
            signals.append((-1, 0.72, f"StochRSI K={k:.1f} D={d:.1f} – overbought zone"))
        elif k > d and k < 50:
            signals.append((+1, 0.50, f"StochRSI K={k:.1f} crossing D={d:.1f} upward from low"))
        elif k < d and k > 50:
            signals.append((-1, 0.50, f"StochRSI K={k:.1f} crossing D={d:.1f} downward from high"))
        else:
            signals.append((0, 0.35, f"StochRSI K={k:.1f} D={d:.1f} – neutral"))

    # ── 5. Moving Average trend ─────────────────────────────────────────────
    if req.ma_50 and req.ma_200:
        if req.ma_50 > req.ma_200 * 1.002:
            signals.append((+1, 0.68, f"MA50={req.ma_50:.2f} > MA200={req.ma_200:.2f} – golden cross / uptrend"))
        elif req.ma_50 < req.ma_200 * 0.998:
            signals.append((-1, 0.65, f"MA50={req.ma_50:.2f} < MA200={req.ma_200:.2f} – death cross / downtrend"))
        else:
            signals.append((0, 0.40, "MA50 ≈ MA200 – trend transition"))
    elif req.ma_50:
        # Price vs MA50
        pct_dev = (price - req.ma_50) / req.ma_50
        if pct_dev < -0.05:
            signals.append((+1, 0.62, f"Price {abs(pct_dev):.1%} below MA50 – oversold vs trend"))
        elif pct_dev > 0.07:
            signals.append((-1, 0.58, f"Price {pct_dev:.1%} above MA50 – extended vs trend"))
        elif pct_dev > 0:
            signals.append((+1, 0.45, f"Price above MA50 – mild uptrend"))
        else:
            signals.append((-1, 0.45, f"Price below MA50 – mild downtrend"))

    # ── 6. Volume confirmation ──────────────────────────────────────────────
    volume_confirms = False
    if req.volume_ratio is not None:
        if req.volume_ratio >= 1.5:
            volume_confirms = True  # high volume confirms the move

    # ── Aggregate signals ───────────────────────────────────────────────────
    buy_score  = sum(w for d, w, _ in signals if d == +1)
    sell_score = sum(w for d, w, _ in signals if d == -1)
    hold_score = sum(w for d, w, _ in signals if d == 0)
    reasons    = [r for _, _, r in signals]

    total = buy_score + sell_score + hold_score or 1.0

    if buy_score > sell_score and buy_score > hold_score:
        final_signal = "BUY"
        net = buy_score - sell_score
        confidence = min(0.45 + net / total * 0.55, 0.94)
        if volume_confirms:
            confidence = min(confidence + 0.05, 0.95)
    elif sell_score > buy_score and sell_score > hold_score:
        final_signal = "SELL"
        net = sell_score - buy_score
        confidence = min(0.45 + net / total * 0.55, 0.94)
        if volume_confirms:
            confidence = min(confidence + 0.05, 0.95)
    else:
        final_signal = "HOLD"
        contest = abs(buy_score - sell_score)
        confidence = max(0.30, 0.50 - contest / total * 0.15)

    if not data_quality:
        confidence = round(confidence * 0.75, 3)  # penalise if RSI was defaulted

    return {
        "signal":     final_signal,
        "confidence": round(confidence, 3),
        "reason":     " | ".join(reasons),
        "agent":      "technical-agent",
        "buy_score":  round(buy_score, 3),
        "sell_score": round(sell_score, 3),
        "indicators_used": len([s for s in signals if s[1] > 0]),
    }
