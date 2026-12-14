import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from api.schemas import HealthResponse, MarketFeatureInput, RiskPredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("riskpulse.api")

MODEL_PATH = Path("artifacts/xgb_risk_model.joblib")
BASELINE_PATH = Path("artifacts/drift_baseline.json")

DEFAULT_FEATURES = [
    "rolling_volatility_24h",
    "momentum_rsi_14",
    "volume_zscore",
    "extreme_gust_or_infra_flag",
    "extreme_precip_or_supply_flag",
]

state: Dict[str, Any] = {
    "model": None,
    "features": DEFAULT_FEATURES,
    "model_loaded": False,
    "drift_baseline": {},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        try:
            loaded = joblib.load(MODEL_PATH)
            if isinstance(loaded, dict) and "model" in loaded:
                state["model"] = loaded["model"]
                state["features"] = loaded.get("features", DEFAULT_FEATURES)
            else:
                state["model"] = loaded
            state["model_loaded"] = True
            logger.info("Loaded XGBoost model artifact from %s", MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load model artifact (%s); using fallback formula.", exc)

    if BASELINE_PATH.exists():
        try:
            state["drift_baseline"] = json.loads(BASELINE_PATH.read_text())
            logger.info("Loaded drift baseline from %s", BASELINE_PATH)
        except Exception as exc:
            logger.warning("Failed to load drift baseline (%s).", exc)

    yield
    state.clear()


app = FastAPI(
    title="RiskPulse Engine API",
    description="Real-time market forecasting fused with binary shock regime detection.",
    version="1.2.0",
    lifespan=lifespan,
)


def classify_risk_regime(volatility: float, shock_flags: List[str]) -> str:
    """Combines rolling volatility with discrete WHI-style shock flags."""
    if len(shock_flags) == 2 or (len(shock_flags) == 1 and volatility > 0.04):
        return "CRITICAL"
    if len(shock_flags) == 1 or volatility > 0.025:
        return "ELEVATED"
    return "LOW"


def score_single_record(payload: MarketFeatureInput) -> RiskPredictionResponse:
    start = time.perf_counter()

    try:
        if state["model_loaded"] and state["model"] is not None:
            row = {
                "rolling_volatility_24h": payload.rolling_volatility_24h,
                "momentum_rsi_14": payload.momentum_rsi_14,
                "volume_zscore": payload.volume_zscore,
                "extreme_gust_or_infra_flag": payload.extreme_gust_or_infra_flag,
                "extreme_precip_or_supply_flag": payload.extreme_precip_or_supply_flag,
            }
            features_df = pd.DataFrame([[row[col] for col in state["features"]]], columns=state["features"])
            pred_return = float(state["model"].predict(features_df)[0])
        else:
            pred_return = (
                (payload.momentum_rsi_14 - 50.0) * 0.0004
                - 0.15 * payload.rolling_volatility_24h
            )

        predicted_price = round(payload.close_lag_1 * (1.0 + pred_return), 4)
        expected_return_pct = round(pred_return * 100.0, 4)

        active_flags: List[str] = []
        if payload.extreme_gust_or_infra_flag == 1:
            active_flags.append("INFRA_DISRUPTION_FLAG")
        if payload.extreme_precip_or_supply_flag == 1:
            active_flags.append("SUPPLY_SHOCK_FLAG")

        regime = classify_risk_regime(payload.rolling_volatility_24h, active_flags)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        return RiskPredictionResponse(
            asset_symbol=payload.asset_symbol,
            predicted_next_price=predicted_price,
            expected_return_pct=expected_return_pct,
            risk_regime=regime,
            active_shock_flags=active_flags,
            inference_latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.exception("Scoring failed for %s", payload.asset_symbol)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=bool(state["model_loaded"]),
        model_version="xgb-whi-v1.2",
    )


@app.get("/model-info")
def model_info():
    """Exposes training cross-validation metrics and baseline metadata."""
    baseline = state.get("drift_baseline", {})
    return {
        "model_version": "xgb-whi-v1.2",
        "model_loaded": bool(state["model_loaded"]),
        "features": state["features"],
        "data_source": baseline.get("data_source"),
        "num_rows": baseline.get("num_rows"),
        "cv_mean_rmse": baseline.get("cv_mean_rmse"),
        "cv_mean_mae": baseline.get("cv_mean_mae"),
        "fold_metrics": baseline.get("fold_metrics", []),
        "feature_importances": baseline.get("feature_importances", {}),
        "feature_stats": baseline.get("feature_stats", {}),
    }


@app.post("/predict", response_model=RiskPredictionResponse)
def predict(payload: MarketFeatureInput):
    return score_single_record(payload)


@app.post("/batch-score", response_model=List[RiskPredictionResponse])
def batch_score(payloads: List[MarketFeatureInput]):
    if not payloads:
        raise HTTPException(status_code=400, detail="Payload list must not be empty.")
    return [score_single_record(item) for item in payloads]


@app.post("/drift-check")
def drift_check(payload: MarketFeatureInput):
    """Flags feature drift when incoming features exceed 3 standard deviations from baseline."""
    stats = state.get("drift_baseline", {}).get("feature_stats", {})
    alerts: Dict[str, float] = {}
    for feat in ["rolling_volatility_24h", "momentum_rsi_14", "volume_zscore"]:
        if feat in stats and stats[feat].get("std", 0) > 0:
            z_score = abs(getattr(payload, feat) - stats[feat]["mean"]) / stats[feat]["std"]
            if z_score > 3.0:
                alerts[feat] = round(float(z_score), 2)
    return {
        "drift_detected": len(alerts) > 0,
        "anomalous_zscores": alerts,
    }
