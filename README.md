# RiskPulse Engine

[![GitHub Repository](https://img.shields.io/badge/GitHub-16aryan%2FRisk__Pulse__Engine-181717?logo=github)](https://github.com/16aryan/Risk_Pulse_Engine)
[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-EB5424.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)

**RiskPulse Engine** is a real-time market forecasting, shock-risk classification, and feature-drift monitoring microservice. It unifies concepts, modeling patterns, and production API/UI architectures from multiple repositories across [@16aryan](https://github.com/16aryan)'s GitHub portfolio into one cohesive end-to-end ML system.

In plain English: it forecasts short-term asset return and next price, fuses the forecast with binary physical/macro shock flags to classify the market into **`LOW`**, **`ELEVATED`**, or **`CRITICAL`** risk regimes, and flags live inputs that drift away from the training baseline.

---

## Upstream GitHub Projects & Lineage (Where the Models, Logic & Data Come From)

RiskPulse Engine synthesizes components from three lines of work in [@16aryan](https://github.com/16aryan)'s GitHub:

| Component in RiskPulse Engine | Origin GitHub Repository | What Was Adapted |
| :--- | :--- | :--- |
| **Return Forecasting Model (`XGBRegressor`, 5-fold `TimeSeriesSplit`)** | [36120-26SP-AT3-Group06-experiments](https://github.com/16aryan/36120-26SP-AT3-Group06-experiments) | Walk-forward expanding-window time-series validation (`TimeSeriesSplit`) and regularized `XGBRegressor` forecasting over crypto momentum, volatility, and volume features (originally developed for Student A's Asset Performance Analytics across an 8-crypto daily panel: `BTC`, `ETH`, `SOL`, `XRP`, `DOGE`, `XMR`, `XLM`, `TRX`). |
| **Production FastAPI Microservice (`/health`, `/predict`, `/model-info`)** | [36120-26SP-AT3-Group06-StudentA-26040826-api](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api) | Lifespan-managed `.joblib` artifact loading, Pydantic request/response contracts, inference latency tracking, and model metadata endpoints. |
| **Interactive Risk & Drift UI (`dashboard/app.py`)** | [36120-26SP-AT3-Group06-streamlit](https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit) | Interactive Streamlit frontend connecting to the FastAPI scoring backend with preset stress scenarios and live output cards. |
| **Binary Shock Flags & Regime Thresholds (`WHI` logic)** | [36120-26SP-AT2-26040826-experiments](https://github.com/16aryan/36120-26SP-AT2-26040826-experiments) & [36120-26SP-AT2-26040826-api](https://github.com/16aryan/36120-26SP-AT2-26040826-api) | Discrete extreme-event hazard threshold logic from the Sydney Weather Intelligence MLaaS project (Open-Meteo extreme wind gust & precipitation hazard flags), generalized here into `extreme_gust_or_infra_flag` (`INFRA_DISRUPTION_FLAG`) and `extreme_precip_or_supply_flag` (`SUPPLY_SHOCK_FLAG`). |
| **Data Warehouse Mart Scaffolding (`data_engineering/dbt_risk_mart/`)** | [data-lakes-postgres-dbt](https://github.com/16aryan/data-lakes-postgres-dbt) | Bronze → Silver → Gold dbt feature-mart layout (currently an empty directory scaffold reserved for plugging in upstream Postgres/dbt tables). |

### About the Training Data (`ml_pipeline/train.py`)
To keep this repository self-contained and immediately reproducible without external API keys or large raw datasets, `generate_training_data()` in [`ml_pipeline/train.py`](ml_pipeline/train.py) generates **3,000 time-ordered synthetic rows** matching the AT3 + WHI feature schema (`rolling_volatility_24h`, `momentum_rsi_14`, `volume_zscore`, `extreme_gust_or_infra_flag`, `extreme_precip_or_supply_flag`) with non-linear shock interaction terms in `target_return`. You can swap `generate_training_data()` with exported AT3 historical crypto + shock CSV/Parquet data at any time.

---

## System Architecture

```mermaid
flowchart LR
    A["Upstream Lineage<br/>AT3 Crypto XGBoost + AT2 WHI Flags"] --> B["ml_pipeline/train.py<br/>5-Fold TimeSeriesSplit"]
    B --> C["artifacts/xgb_risk_model.joblib<br/>artifacts/drift_baseline.json"]
    C --> D["api/main.py (FastAPI)<br/>/predict, /batch-score, /drift-check, /model-info, /health"]
    D --> E["dashboard/app.py<br/>Streamlit Risk & Drift UI"]
    D --> F["tests/test_api.py<br/>PyTest Automated Verification"]
```

---

## What It Does (In 3 Core Stages)

### 1. Walk-Forward Return & Price Forecasting (`ml_pipeline/train.py`)
- Trains an `XGBRegressor` (`n_estimators=250`, `max_depth=4`, `learning_rate=0.04`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_alpha=0.5`, `reg_lambda=1.5`) on 5 features:
  - `rolling_volatility_24h` (`float >= 0`)
  - `momentum_rsi_14` (`0 <= float <= 100`)
  - `volume_zscore` (`float`)
  - `extreme_gust_or_infra_flag` (`0` or `1`)
  - `extreme_precip_or_supply_flag` (`0` or `1`)
- Evaluates with **5-fold expanding-window `TimeSeriesSplit`** (zero future data leakage), then fits the final model on the full ordered dataset and exports:
  - `artifacts/xgb_risk_model.joblib`
  - `artifacts/drift_baseline.json` (saved baseline: `cv_mean_rmse: 0.005834`, `cv_mean_mae: 0.004283`, plus per-feature `mean` and `std`).

### 2. Shock Regime Detection (`api/main.py`)
Even when a point return forecast looks moderate, combining continuous volatility with discrete WHI-style shock flags escalates the risk state via `classify_risk_regime()`:
- **`CRITICAL`**: Both shock flags active (`len(shock_flags) == 2`), **or** 1 shock flag active with `rolling_volatility_24h > 0.04`.
- **`ELEVATED`**: 1 shock flag active, **or** `rolling_volatility_24h > 0.025`.
- **`LOW`**: No active shock flags and `rolling_volatility_24h <= 0.025`.

### 3. Production API, Drift Monitoring & Streamlit UI (`api/`, `dashboard/`)
- **FastAPI (`api/main.py` & `api/schemas.py`)** validates payloads with Pydantic (`MarketFeatureInput`, `RiskPredictionResponse`, `HealthResponse`) and serves:
  - `GET /` — redirects to interactive Swagger UI (`/docs`)
  - `GET /health` — service status, `model_loaded`, `model_version` (`xgb-whi-v1.2`)
  - `GET /model-info` — active feature list plus `cv_mean_rmse` and `cv_mean_mae` from `drift_baseline.json`
  - `POST /predict` — predicted next price, expected return %, risk regime, active shock flags, and inference latency (`ms`)
  - `POST /batch-score` — scores a list of `MarketFeatureInput` records (rejects empty lists with HTTP `400`)
  - `POST /drift-check` — computes $|x - \mu| / \sigma$ against `drift_baseline.json` for `rolling_volatility_24h`, `momentum_rsi_14`, and `volume_zscore`, flagging drift when any z-score exceeds `3.0`
  *(If `artifacts/xgb_risk_model.joblib` is missing at startup, `score_single_record()` gracefully falls back to a deterministic momentum/volatility formula.)*
- **Streamlit Dashboard (`dashboard/app.py`)** provides a visual control panel with live API health/metrics, scenario presets (`Normal Market (LOW)`, `Single Shock (ELEVATED)`, `Dual Shock + Drift (CRITICAL)`), risk regime banners, and feature-drift alerts.

---

## Repository Structure

```text
risk-pulse-engine/
├── api/
│   ├── main.py                  # FastAPI app, lifespan artifact loader, regime & drift endpoints
│   └── schemas.py               # Pydantic request/response contracts
├── artifacts/
│   ├── xgb_risk_model.joblib    # Serialized XGBRegressor + feature list
│   └── drift_baseline.json      # CV metrics & training feature mean/std baseline
├── dashboard/
│   └── app.py                   # Streamlit interactive risk & drift dashboard
├── data_engineering/
│   └── dbt_risk_mart/           # Placeholder directory for future dbt Bronze/Silver/Gold marts
├── ml_pipeline/
│   └── train.py                 # Walk-forward TimeSeriesSplit training & drift baseline export
├── tests/
│   └── test_api.py              # PyTest endpoint & shock-regime tests
├── pytest.ini                   # Sets pythonpath = . for direct pytest execution
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

---

## Quickstart

### 1. Set Up Environment
```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Train Model & Generate Drift Baseline
```zsh
python -m ml_pipeline.train
```

### 3. Run Automated Tests
```zsh
pytest -v
```

### 4. Start the FastAPI Microservice
```zsh
uvicorn api.main:app --reload
```
Open `http://127.0.0.1:8000` (redirects to Swagger UI at `/docs`).

### 5. Launch the Streamlit Dashboard (in a second terminal)
```zsh
source .venv/bin/activate
streamlit run dashboard/app.py
```
Open `http://localhost:8501`.

---

## Why This Project Matters (Portfolio & Interview Summary)
- **End-to-end engineering, not just a notebook:** Connects feature engineering → walk-forward validation (`TimeSeriesSplit`) → serialized artifacts → typed FastAPI serving → automated `pytest` checks → baseline drift monitoring → Streamlit dashboard.
- **Built for production risk teams:** Finance, fintech, energy/commodities, insurance, and enterprise AI teams care about tail-risk regimes, data leakage prevention, and input drift detection—not just raw point accuracy.

### 30-Second Interview Pitch
> *"I combined my UTS Advanced Machine Learning crypto forecasting work with my Weather Hazard Index shock-threshold logic into a FastAPI and Streamlit microservice called RiskPulse Engine. Instead of only outputting a point price forecast, it evaluates market momentum and volatility alongside binary shock indicators to classify risk into Low, Elevated, or Critical regimes—backed by walk-forward TimeSeriesSplit validation, PyTest coverage, and z-score baseline drift checks."*
