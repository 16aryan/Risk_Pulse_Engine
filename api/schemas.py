from typing import Dict, List, Literal
from pydantic import BaseModel, Field


class MarketFeatureInput(BaseModel):
    asset_symbol: str = Field(..., json_schema_extra={"example": "BTC-USD"})
    close_lag_1: float = Field(..., gt=0, json_schema_extra={"example": 94250.50})
    rolling_volatility_24h: float = Field(..., ge=0, json_schema_extra={"example": 0.034})
    momentum_rsi_14: float = Field(..., ge=0, le=100, json_schema_extra={"example": 61.2})
    volume_zscore: float = Field(..., json_schema_extra={"example": 1.45})
    # Binary physical/macro shock flags adapted from WHI (36120-AT2)
    extreme_gust_or_infra_flag: int = Field(0, ge=0, le=1)
    extreme_precip_or_supply_flag: int = Field(0, ge=0, le=1)


class RiskPredictionResponse(BaseModel):
    asset_symbol: str
    predicted_next_price: float
    expected_return_pct: float
    price_interval_90: List[float]
    risk_regime: Literal["LOW", "ELEVATED", "CRITICAL"]
    active_shock_flags: List[str]
    feature_contributions: Dict[str, float]
    inference_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class DriftResponse(BaseModel):
    drift_detected: bool
    anomalous_zscores: Dict[str, float]


class RiskBriefResponse(BaseModel):
    mode: str
    headline: str
    summary: str
    recommended_action: str
    prediction: RiskPredictionResponse
    drift: DriftResponse
