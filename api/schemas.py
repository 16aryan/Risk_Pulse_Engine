from typing import Any, Dict, List, Literal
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


class FeatureBatchDrift(BaseModel):
    psi: float
    ks_statistic: float
    ks_pvalue: float
    drift_detected: bool


class BatchDriftResponse(BaseModel):
    sample_size: int
    drift_detected: bool
    features: Dict[str, FeatureBatchDrift]


class RiskBriefResponse(BaseModel):
    mode: str
    headline: str
    summary: str
    recommended_action: str
    prediction: RiskPredictionResponse
    drift: DriftResponse


class ScenarioSimulationRequest(BaseModel):
    scenario_text: str = Field(
        ...,
        min_length=3,
        json_schema_extra={"example": "ETH-USD volatility spikes to 0.06, RSI drops to 22, volume +4 sigma, supply shock"},
    )
    baseline: MarketFeatureInput


class ScenarioSimulationResponse(BaseModel):
    mode: str
    interpreted_changes: Dict[str, Any]
    stressed_input: MarketFeatureInput
    baseline_prediction: RiskPredictionResponse
    stressed_prediction: RiskPredictionResponse
    stressed_drift: DriftResponse
    regime_changed: bool
    price_delta_pct: float
