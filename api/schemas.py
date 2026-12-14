from typing import List, Literal
from pydantic import BaseModel, Field


class MarketFeatureInput(BaseModel):
    asset_symbol: str = Field(..., examples=["BTC-USD"])
    close_lag_1: float = Field(..., gt=0, examples=[94250.50])
    rolling_volatility_24h: float = Field(..., ge=0, examples=[0.034])
    momentum_rsi_14: float = Field(..., ge=0, le=100, examples=[61.2])
    volume_zscore: float = Field(..., examples=[1.45])
    extreme_gust_or_infra_flag: int = Field(0, ge=0, le=1)
    extreme_precip_or_supply_flag: int = Field(0, ge=0, le=1)


class RiskPredictionResponse(BaseModel):
    asset_symbol: str
    predicted_next_price: float
    expected_return_pct: float
    risk_regime: Literal["LOW", "ELEVATED", "CRITICAL"]
    active_shock_flags: List[str]
    inference_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
