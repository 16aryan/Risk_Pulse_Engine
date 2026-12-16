import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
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
REAL_DATA_PATH = Path("data/real_training_data.csv")


def generate_training_data(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate time-ordered market + WHI shock training data (fallback if real CSV is absent)."""
    rng = np.random.default_rng(seed)
    vol = rng.gamma(shape=2.0, scale=0.012, size=n_rows)
    rsi = np.clip(rng.normal(loc=52.0, scale=14.0, size=n_rows), 5.0, 95.0)
    vol_z = rng.normal(loc=0.0, scale=1.2, size=n_rows)
    infra_flag = rng.binomial(1, 0.08, size=n_rows)
    supply_flag = rng.binomial(1, 0.06, size=n_rows)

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

    return pd.DataFrame(
        {
            "rolling_volatility_24h": vol,
            "momentum_rsi_14": rsi,
            "volume_zscore": vol_z,
            "extreme_gust_or_infra_flag": infra_flag,
            "extreme_precip_or_supply_flag": supply_flag,
            "target_return": target_return,
        }
    )


def load_training_data(n_rows: int = 3000, seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Load real fetched data if present; otherwise fall back to synthetic data."""
    if REAL_DATA_PATH.exists():
        df = pd.read_csv(REAL_DATA_PATH)
        required = FEATURE_COLS + ["target_return"]
        if all(col in df.columns for col in required):
            cleaned = df[required].dropna().reset_index(drop=True)
            if len(cleaned) >= 50:
                return cleaned, "real_api"
    return generate_training_data(n_rows=n_rows, seed=seed), "synthetic"


def compute_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Percentage of predictions matching the actual return direction."""
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0)


def train_and_evaluate() -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    df, data_source = load_training_data()
    print(f"Training on '{data_source}' dataset ({len(df)} rows)")

    X = df[FEATURE_COLS]
    y = df["target_return"]

    # Chronological expanding-window validation (zero future leakage)
    tscv = TimeSeriesSplit(n_splits=5)
    fold_rmses, fold_maes, fold_dir_accs, fold_metrics = [], [], [], []
    ridge_rmses, ridge_maes = [], []
    zero_rmses, zero_maes = [], []
    oof_residuals: list[np.ndarray] = []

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
    ridge_baseline = Ridge(alpha=1.0)

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        y_val_arr = y_val.to_numpy()

        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        ridge_baseline.fit(X_train, y_train)
        ridge_preds = ridge_baseline.predict(X_val)
        zero_preds = np.zeros_like(y_val_arr)

        rmse = float(np.sqrt(mean_squared_error(y_val_arr, preds)))
        mae = float(mean_absolute_error(y_val_arr, preds))
        dir_acc = compute_directional_accuracy(y_val_arr, preds)

        fold_rmses.append(rmse)
        fold_maes.append(mae)
        fold_dir_accs.append(dir_acc)
        oof_residuals.append(y_val_arr - preds)

        ridge_rmses.append(float(np.sqrt(mean_squared_error(y_val_arr, ridge_preds))))
        ridge_maes.append(float(mean_absolute_error(y_val_arr, ridge_preds)))
        zero_rmses.append(float(np.sqrt(mean_squared_error(y_val_arr, zero_preds))))
        zero_maes.append(float(mean_absolute_error(y_val_arr, zero_preds)))

        fold_metrics.append(
            {
                "fold": fold,
                "val_rmse": round(rmse, 6),
                "val_mae": round(mae, 6),
                "directional_accuracy_pct": round(dir_acc, 2),
            }
        )
        print(f"Fold {fold} | Val RMSE: {rmse:.6f} | Val MAE: {mae:.6f} | Dir Acc: {dir_acc:.1f}%")

    # Conformal 90% residual quantiles from out-of-fold validation errors
    all_residuals = np.concatenate(oof_residuals)
    interval_quantiles = {
        "q05": round(float(np.quantile(all_residuals, 0.05)), 6),
        "q95": round(float(np.quantile(all_residuals, 0.95)), 6),
    }

    # Fit final production model on full ordered dataset
    model.fit(X, y)
    joblib.dump(
        {"model": model, "features": FEATURE_COLS, "interval_quantiles": interval_quantiles},
        ARTIFACTS_DIR / "xgb_risk_model.joblib",
    )

    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(FEATURE_COLS, model.feature_importances_)
    }

    baseline_comparison = {
        "xgboost": {"cv_rmse": round(float(np.mean(fold_rmses)), 6), "cv_mae": round(float(np.mean(fold_maes)), 6)},
        "ridge": {"cv_rmse": round(float(np.mean(ridge_rmses)), 6), "cv_mae": round(float(np.mean(ridge_maes)), 6)},
        "zero_return": {"cv_rmse": round(float(np.mean(zero_rmses)), 6), "cv_mae": round(float(np.mean(zero_maes)), 6)},
    }

    # Save training baseline statistics, benchmarks, and CV metrics
    baseline = {
        "data_source": data_source,
        "num_rows": int(len(df)),
        "cv_mean_rmse": baseline_comparison["xgboost"]["cv_rmse"],
        "cv_mean_mae": baseline_comparison["xgboost"]["cv_mae"],
        "directional_accuracy_pct": round(float(np.mean(fold_dir_accs)), 2),
        "interval_quantiles": interval_quantiles,
        "baseline_comparison": baseline_comparison,
        "fold_metrics": fold_metrics,
        "feature_importances": importances,
        "feature_stats": {
            col: {"mean": round(float(X[col].mean()), 6), "std": round(float(X[col].std()), 6)}
            for col in FEATURE_COLS
        },
    }
    with open(ARTIFACTS_DIR / "drift_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)

    print(
        f"\nSaved model & drift baseline ({data_source}). "
        f"Mean CV RMSE: {baseline['cv_mean_rmse']} | Dir Acc: {baseline['directional_accuracy_pct']}%"
    )


if __name__ == "__main__":
    train_and_evaluate()
