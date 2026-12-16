import os
import sys
from pathlib import Path
from typing import Dict, List

import httpx
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_engineering.fetch_real_data import fetch_latest_snapshot

DEFAULT_API_URL = os.getenv("RISK_PULSE_API_URL", "http://127.0.0.1:8000")
SUPPORTED_TICKERS = ["BTC-USD", "ETH-USD", "SOL-USD"]

PRESETS: Dict[str, dict | None] = {
    "Custom": None,
    "Normal Market (LOW)": {
        "asset_symbol": "BTC-USD",
        "close_lag_1": 94250.50,
        "rolling_volatility_24h": 0.0045,
        "momentum_rsi_14": 52.0,
        "volume_zscore": 0.3,
        "extreme_gust_or_infra_flag": False,
        "extreme_precip_or_supply_flag": False,
    },
    "Single Shock (ELEVATED)": {
        "asset_symbol": "BTC-USD",
        "close_lag_1": 94250.50,
        "rolling_volatility_24h": 0.032,
        "momentum_rsi_14": 61.2,
        "volume_zscore": 1.45,
        "extreme_gust_or_infra_flag": True,
        "extreme_precip_or_supply_flag": False,
    },
    "Dual Shock + Drift (CRITICAL)": {
        "asset_symbol": "ETH-USD",
        "close_lag_1": 3450.00,
        "rolling_volatility_24h": 0.095,
        "momentum_rsi_14": 18.0,
        "volume_zscore": 4.5,
        "extreme_gust_or_infra_flag": True,
        "extreme_precip_or_supply_flag": True,
    },
}

DEMO_PORTFOLIO: List[dict] = [
    {
        "asset_symbol": "BTC-USD",
        "close_lag_1": 94250.50,
        "rolling_volatility_24h": 0.005,
        "momentum_rsi_14": 54.0,
        "volume_zscore": 0.4,
        "extreme_gust_or_infra_flag": 0,
        "extreme_precip_or_supply_flag": 0,
    },
    {
        "asset_symbol": "ETH-USD",
        "close_lag_1": 3420.00,
        "rolling_volatility_24h": 0.031,
        "momentum_rsi_14": 62.5,
        "volume_zscore": 1.8,
        "extreme_gust_or_infra_flag": 1,
        "extreme_precip_or_supply_flag": 0,
    },
    {
        "asset_symbol": "SOL-USD",
        "close_lag_1": 188.40,
        "rolling_volatility_24h": 0.072,
        "momentum_rsi_14": 24.0,
        "volume_zscore": 3.9,
        "extreme_gust_or_infra_flag": 1,
        "extreme_precip_or_supply_flag": 1,
    },
]

REGIME_STYLES = {
    "LOW": ("#0f5132", "#d1e7dd", "Normal volatility, no active shock flags."),
    "ELEVATED": ("#664d03", "#fff3cd", "Elevated volatility (> 0.025) or single shock flag active."),
    "CRITICAL": ("#842029", "#f8d7da", "Dual shock flags or single shock with high volatility (> 0.04)."),
}


def fetch_api_status(api_url: str) -> tuple[dict | None, dict | None, str | None]:
    """Query /health and /model-info from the FastAPI backend."""
    try:
        with httpx.Client(base_url=api_url, timeout=3.0) as client:
            health = client.get("/health")
            health.raise_for_status()
            info = client.get("/model-info")
            info.raise_for_status()
            return health.json(), info.json(), None
    except httpx.HTTPError as exc:
        return None, None, str(exc)


def score_and_check_drift(api_url: str, payload: dict) -> tuple[dict, dict]:
    """Send a feature payload to /predict and /drift-check."""
    with httpx.Client(base_url=api_url, timeout=5.0) as client:
        pred_res = client.post("/predict", json=payload)
        pred_res.raise_for_status()
        drift_res = client.post("/drift-check", json=payload)
        drift_res.raise_for_status()
        return pred_res.json(), drift_res.json()


def fetch_risk_brief(api_url: str, payload: dict) -> dict:
    """Request an executive risk brief from POST /risk-brief."""
    with httpx.Client(base_url=api_url, timeout=10.0) as client:
        res = client.post("/risk-brief", json=payload)
        res.raise_for_status()
        return res.json()


def score_batch(api_url: str, payloads: List[dict]) -> List[dict]:
    """Send a list of MarketFeatureInput payloads to /batch-score."""
    with httpx.Client(base_url=api_url, timeout=10.0) as client:
        res = client.post("/batch-score", json=payloads)
        res.raise_for_status()
        return res.json()


def fetch_monitoring_data(api_url: str) -> tuple[dict, list[dict]]:
    """Fetch aggregated metrics and recent prediction audit logs."""
    with httpx.Client(base_url=api_url, timeout=5.0) as client:
        metrics_res = client.get("/metrics")
        metrics_res.raise_for_status()
        hist_res = client.get("/history", params={"limit": 50})
        hist_res.raise_for_status()
        return metrics_res.json(), hist_res.json().get("items", [])


def render_regime_banner(regime: str) -> None:
    """Render a color-coded status banner for the predicted risk regime."""
    fg, bg, caption = REGIME_STYLES.get(regime, ("#212529", "#e9ecef", ""))
    st.markdown(
        f"""
        <div style="padding: 1rem 1.25rem; border-radius: 0.5rem;
                    background-color: {bg}; color: {fg};
                    border-left: 6px solid {fg}; margin-bottom: 1rem;">
            <div style="font-size: 0.85rem; font-weight: 600; letter-spacing: 0.05em;">RISK REGIME</div>
            <div style="font-size: 1.75rem; font-weight: 700;">{regime}</div>
            <div style="font-size: 0.9rem;">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_input_state() -> None:
    """Initialize session state keys for the interactive risk form."""
    defaults = PRESETS["Normal Market (LOW)"]
    assert defaults is not None
    state_defaults = {
        "inp_asset": defaults["asset_symbol"],
        "inp_close": float(defaults["close_lag_1"]),
        "inp_vol": float(defaults["rolling_volatility_24h"]),
        "inp_rsi": float(defaults["momentum_rsi_14"]),
        "inp_vol_z": float(defaults["volume_zscore"]),
        "inp_infra": bool(defaults["extreme_gust_or_infra_flag"]),
        "inp_supply": bool(defaults["extreme_precip_or_supply_flag"]),
        "live_timestamp": None,
        "last_brief": None,
    }
    for key, val in state_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_inputs_to_state(values: dict, timestamp: str | None = None) -> None:
    """Populate session state from either a preset or live data fetch."""
    st.session_state["inp_asset"] = str(values["asset_symbol"])
    st.session_state["inp_close"] = max(0.01, float(values["close_lag_1"]))
    st.session_state["inp_vol"] = min(0.20, max(0.0, float(values["rolling_volatility_24h"])))
    st.session_state["inp_rsi"] = min(100.0, max(0.0, float(values["momentum_rsi_14"])))
    st.session_state["inp_vol_z"] = min(8.0, max(-5.0, float(values["volume_zscore"])))
    st.session_state["inp_infra"] = bool(values["extreme_gust_or_infra_flag"])
    st.session_state["inp_supply"] = bool(values["extreme_precip_or_supply_flag"])
    st.session_state["live_timestamp"] = timestamp


def render_live_scorer_tab(api_url: str, preset_name: str, model_info: dict | None) -> None:
    """Render Tab 1: live single-asset prediction, TreeSHAP attribution, drift monitor, and brief."""
    col_form, col_results = st.columns([1, 1.25], gap="large")

    with col_form:
        st.subheader("Market & Shock Inputs")
        live_col1, live_col2 = st.columns([1, 1.4])
        with live_col1:
            selected_ticker = st.selectbox("Live Ticker", SUPPORTED_TICKERS, label_visibility="collapsed")
        with live_col2:
            if st.button("Fetch Live Market & Weather Snapshot", use_container_width=True):
                try:
                    with st.spinner(f"Fetching {selected_ticker} + Open-Meteo data..."):
                        snap = fetch_latest_snapshot(selected_ticker)
                    apply_inputs_to_state(snap, timestamp=snap.get("timestamp"))
                    st.toast(f"Loaded live {selected_ticker} snapshot ({snap['timestamp']})")
                except Exception as exc:
                    st.warning(f"Live fetch unavailable ({exc}). Using current form values.")

        if st.session_state.get("live_timestamp"):
            st.caption(f"Live snapshot timestamp (UTC): `{st.session_state['live_timestamp']}`")

        with st.form("risk_input_form"):
            asset_symbol = st.text_input("Asset Symbol", key="inp_asset")
            close_lag_1 = st.number_input(
                "Previous Close (`close_lag_1`)",
                min_value=0.01,
                step=100.0,
                format="%.2f",
                key="inp_close",
            )
            rolling_volatility_24h = st.slider(
                "24h Rolling Volatility (`rolling_volatility_24h`)",
                min_value=0.0,
                max_value=0.20,
                step=0.001,
                format="%.4f",
                key="inp_vol",
            )
            momentum_rsi_14 = st.slider(
                "14-Period RSI (`momentum_rsi_14`)",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                key="inp_rsi",
            )
            volume_zscore = st.slider(
                "Volume Z-Score (`volume_zscore`)",
                min_value=-5.0,
                max_value=8.0,
                step=0.05,
                key="inp_vol_z",
            )

            st.markdown("**WHI-Style Binary Shock Flags**")
            infra_flag = st.checkbox("Infrastructure / Gust Shock (`extreme_gust_or_infra_flag`)", key="inp_infra")
            supply_flag = st.checkbox("Supply / Precipitation Shock (`extreme_precip_or_supply_flag`)", key="inp_supply")

            submitted = st.form_submit_button("Run Prediction & Drift Check", type="primary", use_container_width=True)

        if st.button("Generate AI Executive Risk Brief", use_container_width=True):
            payload_for_brief = {
                "asset_symbol": asset_symbol.strip() or "BTC-USD",
                "close_lag_1": float(close_lag_1),
                "rolling_volatility_24h": float(rolling_volatility_24h),
                "momentum_rsi_14": float(momentum_rsi_14),
                "volume_zscore": float(volume_zscore),
                "extreme_gust_or_infra_flag": int(infra_flag),
                "extreme_precip_or_supply_flag": int(supply_flag),
            }
            try:
                st.session_state["last_brief"] = fetch_risk_brief(api_url, payload_for_brief)
            except httpx.HTTPError as exc:
                st.error(f"Brief generation failed: {exc}")

    payload = {
        "asset_symbol": asset_symbol.strip() or "BTC-USD",
        "close_lag_1": float(close_lag_1),
        "rolling_volatility_24h": float(rolling_volatility_24h),
        "momentum_rsi_14": float(momentum_rsi_14),
        "volume_zscore": float(volume_zscore),
        "extreme_gust_or_infra_flag": int(infra_flag),
        "extreme_precip_or_supply_flag": int(supply_flag),
    }

    with col_results:
        st.subheader("Live Risk, Explainability & Drift Output")
        if submitted or preset_name != "Custom" or st.session_state.get("live_timestamp"):
            try:
                prediction, drift = score_and_check_drift(api_url, payload)
                render_regime_banner(prediction["risk_regime"])

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    label=f"Predicted Price ({prediction['asset_symbol']})",
                    value=f"${prediction['predicted_next_price']:,.2f}",
                    delta=f"{prediction['expected_return_pct']:+.4f}%",
                )
                m2.metric("Active Shock Flags", len(prediction["active_shock_flags"]))
                m3.metric("Inference Latency", f"{prediction['inference_latency_ms']} ms")

                low_ci, high_ci = prediction.get("price_interval_90", [None, None])
                if low_ci is not None and high_ci is not None:
                    st.caption(f"90% Conformal Price Interval: `${low_ci:,.2f}` – `${high_ci:,.2f}`")

                if prediction["active_shock_flags"]:
                    st.warning("Active Shock Flags: " + ", ".join(prediction["active_shock_flags"]))
                else:
                    st.info("No active physical/macro shock flags.")

                contribs = prediction.get("feature_contributions", {})
                if contribs:
                    st.markdown("**Per-Prediction TreeSHAP Drivers (Return % Impact)**")
                    shap_df = pd.DataFrame(
                        [{"Feature": k, "Contribution (%)": v} for k, v in contribs.items()]
                    ).set_index("Feature")
                    st.bar_chart(shap_df, height=180)

                st.divider()
                st.subheader("Feature Drift Monitor (`z > 3.0`)")
                stats = (model_info or {}).get("feature_stats", {})
                z_rows = []
                for feat in ["rolling_volatility_24h", "momentum_rsi_14", "volume_zscore"]:
                    if feat in stats and stats[feat].get("std", 0) > 0:
                        z_val = abs(payload[feat] - stats[feat]["mean"]) / stats[feat]["std"]
                        z_rows.append({"Feature": feat, "Z-Score": round(z_val, 2)})

                if drift["drift_detected"]:
                    st.error("Feature drift detected against training baseline!")
                    st.json(drift["anomalous_zscores"])
                else:
                    st.success("No feature drift detected (all monitored features within 3σ of training baseline).")

                if z_rows:
                    z_df = pd.DataFrame(z_rows).set_index("Feature")
                    st.bar_chart(z_df, height=160)

                if st.session_state.get("last_brief"):
                    brief = st.session_state["last_brief"]
                    st.divider()
                    st.subheader(f"Executive Risk Brief (`{brief['mode']}`)")
                    st.markdown(f"**{brief['headline']}**")
                    st.write(brief["summary"])
                    st.info(f"**Recommended Action:** {brief['recommended_action']}")

                with st.expander("Raw API Responses"):
                    st.json({"predict": prediction, "drift_check": drift})
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
        else:
            st.info("Select a preset, fetch a live snapshot, or click **Run Prediction & Drift Check**.")


def render_batch_tab(api_url: str) -> None:
    """Render Tab 2: batch portfolio scoring via POST /batch-score."""
    st.subheader("Batch Portfolio Risk Scoring (`/batch-score`)")
    st.caption("Upload a feature CSV or score the built-in multi-asset portfolio across BTC, ETH, and SOL.")

    demo_df = pd.DataFrame(DEMO_PORTFOLIO)
    c1, c2 = st.columns([1, 2])
    with c1:
        st.download_button(
            label="Download Sample Input CSV",
            data=demo_df.to_csv(index=False),
            file_name="riskpulse_sample_batch.csv",
            mime="text/csv",
            use_container_width=True,
        )
        run_demo = st.button("Score Built-In Demo Portfolio", type="primary", use_container_width=True)
    with c2:
        uploaded = st.file_uploader("Or upload CSV matching MarketFeatureInput columns", type=["csv"])

    input_df = None
    if uploaded is not None:
        input_df = pd.read_csv(uploaded)
    elif run_demo:
        input_df = demo_df

    if input_df is not None:
        try:
            records = input_df.to_dict(orient="records")
            results = score_batch(api_url, records)
            res_df = pd.DataFrame(results)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Assets Scored", len(res_df))
            k2.metric("CRITICAL", int((res_df["risk_regime"] == "CRITICAL").sum()))
            k3.metric("ELEVATED", int((res_df["risk_regime"] == "ELEVATED").sum()))
            k4.metric("LOW", int((res_df["risk_regime"] == "LOW").sum()))

            st.dataframe(res_df, use_container_width=True)
            st.download_button(
                label="Download Scored Results CSV",
                data=res_df.to_csv(index=False),
                file_name="riskpulse_scored_portfolio.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")


def render_diagnostics_tab(model_info: dict | None) -> None:
    """Render Tab 3: walk-forward benchmarks, TimeSeriesSplit metrics, feature importances, and drift baseline."""
    st.subheader("Model & Walk-Forward Validation Diagnostics (`/model-info`)")
    if not model_info:
        st.warning("Connect to the FastAPI backend to view model diagnostics.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Model Version", model_info.get("model_version", "N/A"))
    c2.metric("Data Source", str(model_info.get("data_source") or "N/A"))
    c3.metric("Training Rows", str(model_info.get("num_rows") or "N/A"))
    c4.metric("Mean CV RMSE", str(model_info.get("cv_mean_rmse") or "N/A"))
    dir_acc = model_info.get("directional_accuracy_pct")
    c5.metric("Directional Acc.", f"{dir_acc}%" if dir_acc is not None else "N/A")

    benchmarks = model_info.get("baseline_comparison", {})
    if benchmarks:
        st.markdown("**Walk-Forward Baseline Benchmark (XGBoost vs Ridge vs Zero-Return)**")
        bench_df = pd.DataFrame.from_dict(benchmarks, orient="index")
        b1, b2 = st.columns([1.2, 1], gap="large")
        with b1:
            st.bar_chart(bench_df[["cv_rmse", "cv_mae"]], height=200)
        with b2:
            st.dataframe(bench_df, use_container_width=True)

    col_folds, col_imp = st.columns(2, gap="large")
    with col_folds:
        st.markdown("**5-Fold Expanding-Window `TimeSeriesSplit` Validation**")
        folds = model_info.get("fold_metrics", [])
        if folds:
            fold_df = pd.DataFrame(folds).set_index("fold")
            st.bar_chart(fold_df[["val_rmse", "val_mae"]], height=240)
            st.dataframe(fold_df, use_container_width=True)

    with col_imp:
        st.markdown("**Global XGBoost Feature Importances**")
        imps = model_info.get("feature_importances", {})
        if imps:
            imp_df = pd.DataFrame(
                [{"feature": k, "importance": v} for k, v in imps.items()]
            ).set_index("feature")
            st.bar_chart(imp_df, height=240)

    st.markdown("**Saved Training Drift Baseline (`drift_baseline.json`)**")
    stats = model_info.get("feature_stats", {})
    if stats:
        stats_df = pd.DataFrame.from_dict(stats, orient="index")
        st.dataframe(stats_df, use_container_width=True)


def render_monitoring_tab(api_url: str) -> None:
    """Render Tab 4: live SQLite audit log & serving observability metrics."""
    st.subheader("Live Inference Monitoring & SQLite Audit Log (`/metrics`, `/history`)")
    if st.button("Refresh Monitoring Data"):
        st.rerun()

    try:
        metrics, history = fetch_monitoring_data(api_url)
    except httpx.HTTPError as exc:
        st.warning(f"Monitoring endpoints unavailable: {exc}")
        return

    counts = metrics.get("regime_counts", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Logged Predictions", metrics.get("total_predictions", 0))
    m2.metric("Avg Latency", f"{metrics.get('avg_latency_ms', 0.0)} ms")
    m3.metric("Drift Alerts Logged", metrics.get("drift_alerts_count", 0))
    m4.metric("CRITICAL Events", counts.get("CRITICAL", 0))

    if counts:
        reg_df = pd.DataFrame([{"Regime": k, "Count": v} for k, v in counts.items()]).set_index("Regime")
        st.bar_chart(reg_df, height=180)

    if history:
        st.markdown("**Recent Inference Audit Trail**")
        st.dataframe(pd.DataFrame(history), use_container_width=True)
    else:
        st.info("No predictions logged yet. Run a prediction in the first tab to populate the audit log.")


def main() -> None:
    st.set_page_config(page_title="RiskPulse Engine", page_icon="⚡", layout="wide")
    init_input_state()

    st.title("RiskPulse Engine")
    st.caption(
        "Walk-forward XGBoost forecasting with TreeSHAP attribution, binary WHI shock regimes, "
        "conformal 90% intervals, and live drift monitoring."
    )

    with st.sidebar:
        st.header("API Connection")
        api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL).rstrip("/")
        health, model_info, err = fetch_api_status(api_url)

        if err:
            st.error(f"API unreachable at `{api_url}`")
            st.caption("Start locally: `./demo.sh` or `.venv/bin/uvicorn api.main:app --reload`")
        else:
            st.success(f"Connected ({health.get('model_version', 'unknown')})")
            st.write(f"**Model loaded:** `{health.get('model_loaded')}`")
            if model_info:
                st.write(f"**Data source:** `{model_info.get('data_source', 'unknown')}`")
                if model_info.get("cv_mean_rmse") is not None:
                    st.write(f"**CV Mean RMSE:** `{model_info['cv_mean_rmse']}`")

        st.divider()
        st.header("Scenario Presets")
        preset_name = st.selectbox("Load test scenario", list(PRESETS.keys()))
        if st.button("Apply Preset", use_container_width=True) and PRESETS[preset_name] is not None:
            apply_inputs_to_state(PRESETS[preset_name], timestamp=None)

    tab_live, tab_batch, tab_diag, tab_mon = st.tabs(
        [
            "Live Risk, SHAP & Drift",
            "Batch Portfolio Scoring",
            "Model & Benchmark Diagnostics",
            "Monitoring & Audit Log",
        ]
    )
    with tab_live:
        render_live_scorer_tab(api_url, preset_name, model_info)
    with tab_batch:
        render_batch_tab(api_url)
    with tab_diag:
        render_diagnostics_tab(model_info)
    with tab_mon:
        render_monitoring_tab(api_url)


if __name__ == "__main__":
    main()
