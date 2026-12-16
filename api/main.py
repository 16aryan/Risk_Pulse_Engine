import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import httpx
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from scipy.stats import ks_2samp

from api.schemas import (
    BatchDriftResponse,
    DriftResponse,
    FeatureBatchDrift,
    HealthResponse,
    MarketFeatureInput,
    RiskBriefResponse,
    RiskPredictionResponse,
    ScenarioSimulationRequest,
    ScenarioSimulationResponse,
)
from api.storage import compute_monitoring_metrics, fetch_recent_predictions, init_db, log_prediction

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
DEFAULT_QUANTILES = {"q05": -0.01, "q95": 0.01}

state: Dict[str, Any] = {
    "model": None,
    "features": DEFAULT_FEATURES,
    "interval_quantiles": DEFAULT_QUANTILES,
    "model_loaded": False,
    "drift_baseline": {},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if MODEL_PATH.exists():
        try:
            loaded = joblib.load(MODEL_PATH)
            if isinstance(loaded, dict) and "model" in loaded:
                state["model"] = loaded["model"]
                state["features"] = loaded.get("features", DEFAULT_FEATURES)
                state["interval_quantiles"] = loaded.get("interval_quantiles", DEFAULT_QUANTILES)
            else:
                state["model"] = loaded
            state["model_loaded"] = True
            logger.info("Loaded XGBoost model artifact from %s", MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load model artifact (%s); using fallback formula.", exc)

    if BASELINE_PATH.exists():
        try:
            baseline = json.loads(BASELINE_PATH.read_text())
            state["drift_baseline"] = baseline
            if "interval_quantiles" in baseline:
                state["interval_quantiles"] = baseline["interval_quantiles"]
            logger.info("Loaded drift baseline from %s", BASELINE_PATH)
        except Exception as exc:
            logger.warning("Failed to load drift baseline (%s).", exc)

    yield
    state.clear()


app = FastAPI(
    title="RiskPulse Engine API",
    description=(
        "Real-time market forecasting fused with binary shock regime detection, "
        "TreeSHAP attribution, PSI/KS distribution drift, and AI scenario simulation."
    ),
    version="1.4.0",
    lifespan=lifespan,
)


def classify_risk_regime(volatility: float, shock_flags: List[str]) -> str:
    """Combines rolling volatility with discrete WHI-style shock flags."""
    if len(shock_flags) == 2 or (len(shock_flags) == 1 and volatility > 0.04):
        return "CRITICAL"
    if len(shock_flags) == 1 or volatility > 0.025:
        return "ELEVATED"
    return "LOW"


def compute_drift(payload: MarketFeatureInput) -> DriftResponse:
    """Compare incoming features against training mean/std and flag > 3-sigma anomalies."""
    stats = state.get("drift_baseline", {}).get("feature_stats", {})
    alerts: Dict[str, float] = {}
    for feat in ["rolling_volatility_24h", "momentum_rsi_14", "volume_zscore"]:
        if feat in stats and stats[feat].get("std", 0) > 0:
            z_score = abs(getattr(payload, feat) - stats[feat]["mean"]) / stats[feat]["std"]
            if z_score > 3.0:
                alerts[feat] = round(float(z_score), 2)
    return DriftResponse(drift_detected=len(alerts) > 0, anomalous_zscores=alerts)


def compute_batch_drift(payloads: List[MarketFeatureInput]) -> BatchDriftResponse:
    """Compute PSI and 2-sample KS-test across a batch of inputs vs training distribution."""
    stats = state.get("drift_baseline", {}).get("feature_stats", {})
    feature_results: Dict[str, FeatureBatchDrift] = {}
    any_drift = False

    for feat in ["rolling_volatility_24h", "momentum_rsi_14", "volume_zscore"]:
        batch_vals = np.array([float(getattr(item, feat)) for item in payloads], dtype=float)
        feat_meta = stats.get(feat, {})

        # Population Stability Index (PSI)
        psi_val = 0.0
        edges = feat_meta.get("bin_edges")
        expected_probs = feat_meta.get("bin_probs")
        if edges and expected_probs and len(edges) >= 3:
            extended = [-np.inf] + list(edges[1:-1]) + [np.inf]
            counts, _ = np.histogram(batch_vals, bins=extended)
            actual_probs = np.clip(counts / max(1, len(batch_vals)), 1e-4, None)
            actual_probs = actual_probs / actual_probs.sum()
            exp_arr = np.clip(np.array(expected_probs, dtype=float), 1e-4, None)
            exp_arr = exp_arr / exp_arr.sum()
            psi_val = float(np.sum((actual_probs - exp_arr) * np.log(actual_probs / exp_arr)))

        # Two-sample Kolmogorov-Smirnov test
        ref_sample = feat_meta.get("reference_sample")
        if ref_sample:
            ks_res = ks_2samp(np.array(ref_sample, dtype=float), batch_vals)
            ks_stat, ks_p = float(ks_res.statistic), float(ks_res.pvalue)
        else:
            ks_stat, ks_p = 0.0, 1.0

        feat_drift = psi_val >= 0.25 or ks_p < 0.01
        any_drift = any_drift or feat_drift
        feature_results[feat] = FeatureBatchDrift(
            psi=round(psi_val, 4),
            ks_statistic=round(ks_stat, 4),
            ks_pvalue=round(ks_p, 6),
            drift_detected=feat_drift,
        )

    return BatchDriftResponse(
        sample_size=len(payloads),
        drift_detected=any_drift,
        features=feature_results,
    )


def compute_feature_contributions(
    features_df: pd.DataFrame | None, payload: MarketFeatureInput
) -> Dict[str, float]:
    """Compute per-feature return (%) contributions via XGBoost TreeSHAP or fallback weights."""
    feature_names = state.get("features", DEFAULT_FEATURES)
    if state.get("model_loaded") and state.get("model") is not None and features_df is not None:
        booster = state["model"].get_booster()
        contribs = booster.predict(xgb.DMatrix(features_df), pred_contribs=True)[0]
        return {
            feat: round(float(contribs[idx]) * 100.0, 4)
            for idx, feat in enumerate(feature_names)
        }

    return {
        "rolling_volatility_24h": round(-0.15 * payload.rolling_volatility_24h * 100.0, 4),
        "momentum_rsi_14": round((payload.momentum_rsi_14 - 50.0) * 0.0004 * 100.0, 4),
        "volume_zscore": 0.0,
        "extreme_gust_or_infra_flag": 0.0,
        "extreme_precip_or_supply_flag": 0.0,
    }


def score_single_record(payload: MarketFeatureInput) -> RiskPredictionResponse:
    start = time.perf_counter()

    try:
        features_df = None
        if state.get("model_loaded") and state.get("model") is not None:
            row = {
                "rolling_volatility_24h": payload.rolling_volatility_24h,
                "momentum_rsi_14": payload.momentum_rsi_14,
                "volume_zscore": payload.volume_zscore,
                "extreme_gust_or_infra_flag": payload.extreme_gust_or_infra_flag,
                "extreme_precip_or_supply_flag": payload.extreme_precip_or_supply_flag,
            }
            feature_cols = state.get("features", DEFAULT_FEATURES)
            features_df = pd.DataFrame([[row[col] for col in feature_cols]], columns=feature_cols)
            pred_return = float(state["model"].predict(features_df)[0])
        else:
            pred_return = (
                (payload.momentum_rsi_14 - 50.0) * 0.0004
                - 0.15 * payload.rolling_volatility_24h
            )

        quantiles = state.get("interval_quantiles", DEFAULT_QUANTILES)
        lower_price = round(payload.close_lag_1 * (1.0 + pred_return + float(quantiles["q05"])), 4)
        upper_price = round(payload.close_lag_1 * (1.0 + pred_return + float(quantiles["q95"])), 4)
        predicted_price = round(payload.close_lag_1 * (1.0 + pred_return), 4)
        expected_return_pct = round(pred_return * 100.0, 4)

        active_flags: List[str] = []
        if payload.extreme_gust_or_infra_flag == 1:
            active_flags.append("INFRA_DISRUPTION_FLAG")
        if payload.extreme_precip_or_supply_flag == 1:
            active_flags.append("SUPPLY_SHOCK_FLAG")

        regime = classify_risk_regime(payload.rolling_volatility_24h, active_flags)
        contribs = compute_feature_contributions(features_df, payload)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        return RiskPredictionResponse(
            asset_symbol=payload.asset_symbol,
            predicted_next_price=predicted_price,
            expected_return_pct=expected_return_pct,
            price_interval_90=[min(lower_price, upper_price), max(lower_price, upper_price)],
            risk_regime=regime,
            active_shock_flags=active_flags,
            feature_contributions=contribs,
            inference_latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.exception("Scoring failed for %s", payload.asset_symbol)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


def build_risk_brief(prediction: RiskPredictionResponse, drift: DriftResponse) -> RiskBriefResponse:
    """Generate an executive risk memo via LLM (if API key configured) or deterministic rules."""
    top_driver = max(prediction.feature_contributions.items(), key=lambda kv: abs(kv[1]), default=("none", 0.0))
    prompt_context = (
        f"Asset: {prediction.asset_symbol}, Regime: {prediction.risk_regime}, "
        f"Expected Return: {prediction.expected_return_pct:+.4f}%, "
        f"Predicted Price: ${prediction.predicted_next_price:,.2f} "
        f"(90% CI: ${prediction.price_interval_90[0]:,.2f}-${prediction.price_interval_90[1]:,.2f}), "
        f"Top SHAP Driver: {top_driver[0]} ({top_driver[1]:+.4f}%), "
        f"Shock Flags: {prediction.active_shock_flags or 'None'}, "
        f"Drift Detected: {drift.drift_detected} ({drift.anomalous_zscores})."
    )

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            res = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}"},
                json={
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return JSON with keys headline, summary, recommended_action for a risk desk.",
                        },
                        {"role": "user", "content": prompt_context},
                    ],
                    "response_format": {"type": "json_object"},
                },
                timeout=8.0,
            )
            res.raise_for_status()
            parsed = json.loads(res.json()["choices"][0]["message"]["content"])
            return RiskBriefResponse(
                mode="openai_llm",
                headline=parsed["headline"],
                summary=parsed["summary"],
                recommended_action=parsed["recommended_action"],
                prediction=prediction,
                drift=drift,
            )
        except Exception as exc:
            logger.warning("OpenAI risk brief failed (%s); using deterministic fallback.", exc)

    actions = {
        "LOW": "Maintain standard position sizing and routine hourly drift monitoring.",
        "ELEVATED": "Tighten stop-loss thresholds and monitor shock flags before adding exposure.",
        "CRITICAL": "Halt automated exposure increases, hedge downside tail risk, and escalate to risk desk.",
    }
    drift_note = (
        f"Input drift flagged on {', '.join(drift.anomalous_zscores.keys())} (>3σ)."
        if drift.drift_detected
        else "All monitored features remain within 3σ of the training baseline."
    )
    shock_note = (
        f"Active shock triggers: {', '.join(prediction.active_shock_flags)}."
        if prediction.active_shock_flags
        else "No external WHI shock triggers are active."
    )
    return RiskBriefResponse(
        mode="deterministic_fallback",
        headline=f"{prediction.asset_symbol}: {prediction.risk_regime} Risk Regime ({prediction.expected_return_pct:+.4f}%)",
        summary=(
            f"Forecast next price is ${prediction.predicted_next_price:,.2f} "
            f"(90% interval ${prediction.price_interval_90[0]:,.2f}–${prediction.price_interval_90[1]:,.2f}). "
            f"Primary TreeSHAP driver: {top_driver[0]} ({top_driver[1]:+.4f}%). "
            f"{shock_note} {drift_note}"
        ),
        recommended_action=actions[prediction.risk_regime],
        prediction=prediction,
        drift=drift,
    )


def parse_scenario_to_payload(
    scenario_text: str, baseline: MarketFeatureInput
) -> tuple[MarketFeatureInput, Dict[str, Any], str]:
    """Parse natural-language stress instructions into a MarketFeatureInput override."""
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            res = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}"},
                json={
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Extract any overrides from the scenario into JSON with optional keys: "
                                "asset_symbol, close_lag_1, rolling_volatility_24h, momentum_rsi_14, "
                                "volume_zscore, extreme_gust_or_infra_flag (0/1), extreme_precip_or_supply_flag (0/1)."
                            ),
                        },
                        {"role": "user", "content": f"Baseline: {baseline.model_dump_json()} | Scenario: {scenario_text}"},
                    ],
                    "response_format": {"type": "json_object"},
                },
                timeout=8.0,
            )
            res.raise_for_status()
            overrides = json.loads(res.json()["choices"][0]["message"]["content"])
            merged = {**baseline.model_dump(), **overrides}
            stressed = MarketFeatureInput(**merged)
            return stressed, overrides, "openai_llm"
        except Exception as exc:
            logger.warning("OpenAI scenario parse failed (%s); using deterministic parser.", exc)

    text = scenario_text.lower()
    data = baseline.model_dump()
    changes: Dict[str, Any] = {}

    for sym in ("BTC-USD", "ETH-USD", "SOL-USD"):
        if sym.lower() in text or sym.split("-")[0].lower() in re.findall(r"[a-z]+", text):
            data["asset_symbol"] = sym
            changes["asset_symbol"] = sym
            break

    vol_match = re.search(r"vol(?:atility)?[^0-9.-]*([0-9]*\.?[0-9]+)", text)
    if vol_match:
        val = float(vol_match.group(1))
        if "x" in text[vol_match.end() : vol_match.end() + 2]:
            val = min(0.5, data["rolling_volatility_24h"] * val)
        data["rolling_volatility_24h"] = max(0.0, val)
        changes["rolling_volatility_24h"] = round(data["rolling_volatility_24h"], 4)
    elif any(k in text for k in ("crash", "panic", "extreme volatility", "vol spike")):
        data["rolling_volatility_24h"] = max(data["rolling_volatility_24h"], 0.06)
        changes["rolling_volatility_24h"] = 0.06

    rsi_match = re.search(r"rsi[^0-9.-]*([0-9]*\.?[0-9]+)", text)
    if rsi_match:
        data["momentum_rsi_14"] = min(100.0, max(0.0, float(rsi_match.group(1))))
        changes["momentum_rsi_14"] = data["momentum_rsi_14"]
    elif any(k in text for k in ("selloff", "crash", "oversold")):
        data["momentum_rsi_14"] = 22.0
        changes["momentum_rsi_14"] = 22.0

    volz_match = re.search(r"volume[^0-9+-]*([+-]?[0-9]*\.?[0-9]+)", text)
    if volz_match:
        data["volume_zscore"] = float(volz_match.group(1))
        changes["volume_zscore"] = data["volume_zscore"]
    elif any(k in text for k in ("volume spike", "surge")):
        data["volume_zscore"] = 3.5
        changes["volume_zscore"] = 3.5

    if any(k in text for k in ("both shock", "dual shock")):
        data["extreme_gust_or_infra_flag"] = 1
        data["extreme_precip_or_supply_flag"] = 1
        changes["extreme_gust_or_infra_flag"] = 1
        changes["extreme_precip_or_supply_flag"] = 1
    else:
        if any(k in text for k in ("infra", "outage", "gust", "wind", "grid")):
            data["extreme_gust_or_infra_flag"] = 1
            changes["extreme_gust_or_infra_flag"] = 1
        if any(k in text for k in ("supply", "precip", "rain", "macro shock", "liquidity")):
            data["extreme_precip_or_supply_flag"] = 1
            changes["extreme_precip_or_supply_flag"] = 1

    return MarketFeatureInput(**data), changes, "deterministic_parser"


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=bool(state.get("model_loaded")),
        model_version="xgb-whi-v1.4",
    )


@app.get("/model-info")
def model_info():
    """Exposes training cross-validation metrics, benchmarks, backtest, and baseline metadata."""
    baseline = state.get("drift_baseline", {})
    return {
        "model_version": "xgb-whi-v1.4",
        "model_loaded": bool(state.get("model_loaded")),
        "features": state.get("features", DEFAULT_FEATURES),
        "data_source": baseline.get("data_source"),
        "num_rows": baseline.get("num_rows"),
        "cv_mean_rmse": baseline.get("cv_mean_rmse"),
        "cv_mean_mae": baseline.get("cv_mean_mae"),
        "directional_accuracy_pct": baseline.get("directional_accuracy_pct"),
        "interval_quantiles": state.get("interval_quantiles", DEFAULT_QUANTILES),
        "baseline_comparison": baseline.get("baseline_comparison", {}),
        "backtest_summary": baseline.get("backtest_summary", {}),
        "backtest_curve": baseline.get("backtest_curve", []),
        "fold_metrics": baseline.get("fold_metrics", []),
        "feature_importances": baseline.get("feature_importances", {}),
        "feature_stats": baseline.get("feature_stats", {}),
    }


@app.post("/predict", response_model=RiskPredictionResponse)
def predict(payload: MarketFeatureInput):
    result = score_single_record(payload)
    drift = compute_drift(payload)
    log_prediction(
        asset_symbol=result.asset_symbol,
        close_lag_1=payload.close_lag_1,
        predicted_next_price=result.predicted_next_price,
        expected_return_pct=result.expected_return_pct,
        risk_regime=result.risk_regime,
        active_shock_flags=result.active_shock_flags,
        drift_detected=drift.drift_detected,
        inference_latency_ms=result.inference_latency_ms,
    )
    return result


@app.post("/batch-score", response_model=List[RiskPredictionResponse])
def batch_score(payloads: List[MarketFeatureInput]):
    if not payloads:
        raise HTTPException(status_code=400, detail="Payload list must not be empty.")
    return [score_single_record(item) for item in payloads]


@app.post("/drift-check", response_model=DriftResponse)
def drift_check(payload: MarketFeatureInput):
    """Flags feature drift when incoming features exceed 3 standard deviations from baseline."""
    return compute_drift(payload)


@app.post("/batch-drift", response_model=BatchDriftResponse)
def batch_drift(payloads: List[MarketFeatureInput]):
    """Compute PSI and Kolmogorov-Smirnov distribution drift across a batch of inputs."""
    if len(payloads) < 5:
        raise HTTPException(status_code=400, detail="Provide at least 5 records for distribution drift testing.")
    return compute_batch_drift(payloads)


@app.post("/risk-brief", response_model=RiskBriefResponse)
def risk_brief(payload: MarketFeatureInput):
    """Return prediction, drift status, and an executive risk memo."""
    prediction = score_single_record(payload)
    drift = compute_drift(payload)
    return build_risk_brief(prediction, drift)


@app.post("/simulate-scenario", response_model=ScenarioSimulationResponse)
def simulate_scenario(req: ScenarioSimulationRequest):
    """Translate a natural-language stress scenario into feature overrides and compare baseline vs stressed risk."""
    stressed_input, changes, mode = parse_scenario_to_payload(req.scenario_text, req.baseline)
    base_pred = score_single_record(req.baseline)
    stressed_pred = score_single_record(stressed_input)
    stressed_drift = compute_drift(stressed_input)
    price_delta_pct = round(
        ((stressed_pred.predicted_next_price - base_pred.predicted_next_price) / base_pred.predicted_next_price) * 100.0,
        4,
    )
    return ScenarioSimulationResponse(
        mode=mode,
        interpreted_changes=changes,
        stressed_input=stressed_input,
        baseline_prediction=base_pred,
        stressed_prediction=stressed_pred,
        stressed_drift=stressed_drift,
        regime_changed=base_pred.risk_regime != stressed_pred.risk_regime,
        price_delta_pct=price_delta_pct,
    )


@app.get("/history")
def prediction_history(limit: int = Query(50, ge=1, le=500)):
    """Fetch recent logged predictions from SQLite."""
    return {"items": fetch_recent_predictions(limit=limit)}


@app.get("/metrics")
def monitoring_metrics():
    """Return aggregated live inference metrics from SQLite."""
    return compute_monitoring_metrics()
