from pydantic import BaseModel
from typing import Literal, Optional


class AgentSignal(BaseModel):
    signal: Literal["BUY", "SELL", "HOLD"]
    confidence: float  # 0.0 - 1.0
    reason: str
    agent: str


class MarketData(BaseModel):
    symbol: str
    price: float
    open: float
    high: float
    low: float
    close: float
    volume: int
    rsi: Optional[float] = None
    ma_50: Optional[float] = None
    ma_200: Optional[float] = None
    volatility: Optional[float] = None


class OrchestratorDecision(BaseModel):
    symbol: str
    decision: Literal["BUY", "SELL", "HOLD"]
    confidence: float
    explanation: str
    signals: list[AgentSignal]
