import os
import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("RISK_PULSE_API_URL", "http://127.0.0.1:8000")

PRESETS = {
    "Custom": None,
    "Normal Market (LOW)": {
        "asset_symbol": "BTC-USD",
        "close_lag_1": 94250.50,
        "rolling_volatility_24h": 0.018,
        "momentum_rsi_14": 54.0,
        "volume_zscore": 0.4,
        "extreme_gust_or_infra_flag": False,
        "extreme_precip_or_supply_flag": False,
    },
    "Single Shock (ELEVATED)": {
        "asset_symbol": "BTC-USD",
        "close_lag_1": 94250.50,
        "rolling_volatility_24h": 0.034,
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

DEFAULT_INPUTS = {
    "asset_symbol": "BTC-USD",
    "close_lag_1": 94250.50,
    "rolling_volatility_24h": 0.034,
    "momentum_rsi_14": 61.2,
    "volume_zscore": 1.45,
    "extreme_gust_or_infra_flag": False,
    "extreme_precip_or_supply_flag": False,
}

REGIME_STYLES = {
    "LOW": ("#0f5132", "#d1e7dd", "Normal volatility, no active shock flags."),
    "ELEVATED": ("#664d03", "#fff3cd", "Elevated volatility or single shock flag active."),
    "CRITICAL": ("#842029", "#f8d7da", "Dual shock flags or single shock with high volatility (> 0.04)."),
}


def init_input_state() -> None:
    """Initialize form widget keys in session_state once."""
    for key, val in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "last_preset" not in st.session_state:
        st.session_state["last_preset"] = "Custom"


def apply_preset_if_changed(preset_name: str) -> None:
    """Overwrite widget session_state values when the user selects a new preset."""
    if preset_name != st.session_state["last_preset"]:
        st.session_state["last_preset"] = preset_name
        chosen = PRESETS[preset_name]
        if chosen is not None:
            for key, val in chosen.items():
                st.session_state[key] = val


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


def main() -> None:
    st.set_page_config(page_title="RiskPulse Engine", page_icon="⚡", layout="wide")
    init_input_state()

    st.title("RiskPulse Engine")
    st.caption("Short-term price forecasting fused with binary shock regime detection and feature drift monitoring.")

    with st.sidebar:
        st.header("API Connection")
        api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL).rstrip("/")
        health, model_info, err = fetch_api_status(api_url)

        if err:
            st.error(f"API unreachable at `{api_url}`")
            st.caption("Start it with: `uvicorn api.main:app --reload`")
        else:
            st.success(f"Connected ({health.get('model_version', 'unknown')})")
            st.write(f"**Model loaded:** `{health.get('model_loaded')}`")
            if model_info:
                if model_info.get("cv_mean_rmse") is not None:
                    st.write(f"**CV Mean RMSE:** `{model_info['cv_mean_rmse']}`")
                if model_info.get("cv_mean_mae") is not None:
                    st.write(f"**CV Mean MAE:** `{model_info['cv_mean_mae']}`")

        st.divider()
        st.header("Scenario Presets")
        preset_name = st.selectbox("Load test scenario", list(PRESETS.keys()))
        apply_preset_if_changed(preset_name)

    col_form, col_results = st.columns([1, 1.2], gap="large")

    with col_form:
        st.subheader("Market & Shock Inputs")
        with st.form("risk_input_form"):
            asset_symbol = st.text_input("Asset Symbol", key="asset_symbol")
            close_lag_1 = st.number_input(
                "Previous Close (`close_lag_1`)",
                min_value=0.01,
                step=100.0,
                format="%.2f",
                key="close_lag_1",
            )
            rolling_volatility_24h = st.slider(
                "24h Rolling Volatility (`rolling_volatility_24h`)",
                min_value=0.0,
                max_value=0.20,
                step=0.001,
                format="%.3f",
                key="rolling_volatility_24h",
            )
            momentum_rsi_14 = st.slider(
                "14-Period RSI (`momentum_rsi_14`)",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                key="momentum_rsi_14",
            )
            volume_zscore = st.slider(
                "Volume Z-Score (`volume_zscore`)",
                min_value=-5.0,
                max_value=8.0,
                step=0.05,
                key="volume_zscore",
            )

            st.markdown("**WHI-Style Binary Shock Flags**")
            infra_flag = st.checkbox(
                "Infrastructure / Gust Shock (`extreme_gust_or_infra_flag`)",
                key="extreme_gust_or_infra_flag",
            )
            supply_flag = st.checkbox(
                "Supply / Precipitation Shock (`extreme_precip_or_supply_flag`)",
                key="extreme_precip_or_supply_flag",
            )

            submitted = st.form_submit_button("Run Prediction & Drift Check", type="primary", use_container_width=True)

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
        st.subheader("Live Risk & Drift Output")
        if submitted or preset_name != "Custom":
            try:
                prediction, drift = score_and_check_drift(api_url, payload)
                render_regime_banner(prediction["risk_regime"])

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    label=f"Predicted Price ({prediction['asset_symbol']})",
                    value=f"${prediction['predicted_next_price']:,.2f}",
                    delta=f"{prediction['expected_return_pct']:+.4f}%",
                )
                m2.metric(
                    label="Active Shock Flags",
                    value=len(prediction["active_shock_flags"]),
                )
                m3.metric(
                    label="Inference Latency",
                    value=f"{prediction['inference_latency_ms']} ms",
                )

                if prediction["active_shock_flags"]:
                    st.warning("Active Shock Flags: " + ", ".join(prediction["active_shock_flags"]))
                else:
                    st.info("No active physical/macro shock flags.")

                st.divider()
                st.subheader("Feature Drift Monitor (`z > 3.0`)")
                if drift["drift_detected"]:
                    st.error("Feature drift detected against training baseline!")
                    st.json(drift["anomalous_zscores"])
                else:
                    st.success("No feature drift detected (all monitored features within 3σ of training baseline).")

                with st.expander("Raw API Responses"):
                    st.json({"predict": prediction, "drift_check": drift})
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
        else:
            st.info("Select a scenario preset or adjust inputs on the left and click **Run Prediction & Drift Check**.")


if __name__ == "__main__":
    main()
