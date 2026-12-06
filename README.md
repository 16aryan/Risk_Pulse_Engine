# RiskPulse Engine

RiskPulse Engine is a real-time market forecasting and shock-risk alert system built by combining your UTS 36120 Cryptocurrency Forecasting Pipeline & FastAPI app with your Weather Hazard Index (WHI) binary threshold risk logic.

In plain English: it predicts short-term price movement and flags when a market or operational environment is entering a dangerous "shock" regime.

## What It Actually Does (In 3 Simple Parts)

### 1. Forecasts Expected Return & Next Price (XGBoost)
- Looks at time-series signals like recent volatility (`rolling_volatility_24h`), momentum (`momentum_rsi_14`), and trading volume (`volume_zscore`).
- Uses walk-forward time-series validation so the model is tested strictly on future windows—avoiding data leakage.

### 2. Detects Shock Regimes (`LOW`, `ELEVATED`, `CRITICAL`)
- Real-world markets don't just move smoothly; sudden external shocks (like infrastructure outages or supply disruptions—modeled after your WHI physical threshold flags) change how risky a position is.
- Even if a price forecast looks moderate, active shock flags + high volatility push the status to `ELEVATED` or `CRITICAL`.

### 3. Serves Predictions & Checks Drift via API (FastAPI + `/drift-check`)
- Exposes endpoints (`/predict`, `/batch-score`, `/drift-check`, `/health`) so another app or dashboard can query live risk scores fast.
- Checks whether incoming live inputs are drifting far away from what the model was trained on (using z-score checks against `drift_baseline.json`).

## Why This Is Great to Show Sydney Employers
- **It shows end-to-end thinking, not just a Jupyter notebook:** You have data/features → walk-forward model training → saved artifacts → REST API serving → automated tests (`pytest`) → drift monitoring.
- **It fits Sydney's job market:** Finance, fintech, energy/commodities, insurance, and enterprise AI teams in Sydney care heavily about risk regimes, model reliability, and production APIs, not just raw model accuracy.
- **It ties directly to your UTS work & skills:** It merges two real coursework artifacts from 36120 into one cohesive story you can explain clearly in interviews.

## How to Explain It in 30 Seconds in an Interview
> "I combined my UTS Advanced Machine Learning forecasting work with my Weather Hazard Index shock-threshold logic into a FastAPI microservice called RiskPulse Engine. Instead of only outputting a point forecast, it evaluates market momentum and volatility alongside binary shock indicators to classify risk into Low, Elevated, or Critical regimes, with walk-forward validation, PyTest coverage, and baseline drift checks."
