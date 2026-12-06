import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

FEATURE_COLS = [
    "rolling_volatility_24h",
    "momentum_rsi_14",
    "volume_zscore",
    "extreme_gust_or_infra_flag",
    "extreme_precip_or_supply_flag",
]

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def generate_training_data(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generates time-ordered market + WHI shock training data (swap with your AT3 CSV anytime)."""
    rng = np.random.default_rng(seed)
    vol = rng.gamma(shape=2.0, scale=0.012, size=n_rows)
    rsi = np.clip(rng.normal(loc=52.0, scale=14.0, size=n_rows), 5.0, 95.0)
    vol_z = rng.normal(loc=0.0, scale=1.2, size=n_rows)
    infra_flag = rng.binomial(1, 0.08, size=n_rows)
    supply_flag = rng.binomial(1, 0.06, size=n_rows)

    # True underlying return signal with non-linear shock interactions
    noise = rng.normal(0, 0.004, size=n_rows)
    target_return = (
        0.00035 * (rsi - 50.0)
        - 0.18 * vol
        - 0.012 * infra_flag
        - 0.015 * supply_flag
        - 0.025 * (infra_flag * supply_flag)
        + 0.0015 * np.tanh(vol_z)
        + noise
    )

    return pd.DataFrame({
        "rolling_volatility_24h": vol,
        "momentum_rsi_14": rsi,
        "volume_zscore": vol_z,
        "extreme_gust_or_infra_flag": infra_flag,
        "extreme_precip_or_supply_flag": supply_flag,
        "target_return": target_return,
    })


def train_and_evaluate():
    df = generate_training_data()
    X = df[FEATURE_COLS]
    y = df["target_return"]

    # Chronological expanding-window validation (zero future leakage)
    tscv = TimeSeriesSplit(n_splits=5)
    fold_rmses, fold_maes = [], []

    model = XGBRegressor(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.5,
        random_state=42,
    )

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        mae = float(mean_absolute_error(y_val, preds))
        fold_rmses.append(rmse)
        fold_maes.append(mae)
        print(f"Fold {fold} | Val RMSE: {rmse:.6f} | Val MAE: {mae:.6f}")

    # Fit final production model on full ordered dataset
    model.fit(X, y)
    joblib.dump({"model": model, "features": FEATURE_COLS}, ARTIFACTS_DIR / "xgb_risk_model.joblib")

    # Save training baseline statistics for live drift detection
    baseline = {
        "cv_mean_rmse": round(float(np.mean(fold_rmses)), 6),
        "cv_mean_mae": round(float(np.mean(fold_maes)), 6),
        "feature_stats": {
            col: {"mean": round(float(X[col].mean()), 6), "std": round(float(X[col].std()), 6)}
            for col in FEATURE_COLS
        },
    }
    with open(ARTIFACTS_DIR / "drift_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)

    print(f"\nSaved model & drift baseline. Mean CV RMSE: {baseline['cv_mean_rmse']}")


if __name__ == "__main__":
    train_and_evaluate()
