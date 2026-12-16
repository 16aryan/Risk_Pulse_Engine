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
MONITORED_CONTINUOUS = ["rolling_volatility_24h", "momentum_rsi_14", "volume_zscore"]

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
            keep = (["timestamp"] if "timestamp" in df.columns else []) + required
            cleaned = df[keep].dropna().reset_index(drop=True)
            if len(cleaned) >= 50:
                return cleaned, "real_api"
    return generate_training_data(n_rows=n_rows, seed=seed), "synthetic"


def compute_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Percentage of predictions matching the actual return direction."""
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0)


def _exposure_weight(volatility: float, infra_flag: int, supply_flag: int, pred_ret: float, vol_threshold: float) -> float:
    """Map RiskPulse shock flags, relative volatility, and forecast sign into exposure in [0.0, 1.0]."""
    shocks = int(infra_flag) + int(supply_flag)
    if shocks >= 2 or (shocks == 1 and volatility > vol_threshold):
        return 0.0
    if shocks == 1 or (volatility > vol_threshold and pred_ret <= 0):
        return 0.25
    if pred_ret <= 0 or volatility > vol_threshold:
        return 0.5
    return 1.0


def compute_backtest_metrics(returns: np.ndarray, periods_per_year: int = 24 * 365) -> dict:
    """Compute cumulative return, annualized Sharpe ratio, and max drawdown for a return series."""
    if len(returns) == 0:
        return {"cumulative_return_pct": 0.0, "annualized_sharpe": 0.0, "max_drawdown_pct": 0.0}
    equity = np.cumprod(1.0 + returns)
    cum_ret = (equity[-1] - 1.0) * 100.0
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    max_dd = float(np.min(drawdowns) * 100.0)
    std = float(np.std(returns))
    sharpe = float((np.mean(returns) / std) * np.sqrt(periods_per_year)) if std > 1e-12 else 0.0
    return {
        "cumulative_return_pct": round(float(cum_ret), 2),
        "annualized_sharpe": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
    }


def run_oof_backtest(
    X_oof: pd.DataFrame,
    y_oof: np.ndarray,
    preds_oof: np.ndarray,
    timestamps_oof: pd.Series | None = None,
) -> tuple[dict, list[dict]]:
    """Compare Equal-Weight Buy-and-Hold vs RiskPulse Regime-Gated exposure on out-of-fold predictions."""
    vol_threshold = float(X_oof["rolling_volatility_24h"].quantile(0.75))
    weights = np.array(
        [
            _exposure_weight(
                float(row.rolling_volatility_24h),
                int(row.extreme_gust_or_infra_flag),
                int(row.extreme_precip_or_supply_flag),
                float(pred),
                vol_threshold,
            )
            for row, pred in zip(X_oof.itertuples(index=False), preds_oof)
        ]
    )
    bt_df = pd.DataFrame({"bh": y_oof, "rp": y_oof * weights})
    if timestamps_oof is not None:
        bt_df["ts"] = timestamps_oof.values
        grouped = bt_df.groupby("ts", sort=False)[["bh", "rp"]].mean()
        bh_series = grouped["bh"].to_numpy()
        rp_series = grouped["rp"].to_numpy()
    else:
        bh_series = bt_df["bh"].to_numpy()
        rp_series = bt_df["rp"].to_numpy()

    summary = {
        "buy_and_hold": compute_backtest_metrics(bh_series),
        "riskpulse_gated": compute_backtest_metrics(rp_series),
    }

    bh_curve = np.cumprod(1.0 + bh_series)
    rp_curve = np.cumprod(1.0 + rp_series)
    step = max(1, len(bh_series) // 60)
    indices = list(range(0, len(bh_series), step))
    if indices[-1] != len(bh_series) - 1:
        indices.append(len(bh_series) - 1)

    curve = [
        {
            "bar": int(idx),
            "buy_and_hold_index": round(float(bh_curve[idx]), 4),
            "riskpulse_gated_index": round(float(rp_curve[idx]), 4),
        }
        for idx in indices
    ]
    return summary, curve


def build_distribution_baseline(X: pd.DataFrame) -> dict:
    """Build mean/std, 10-bin histogram probabilities (for PSI), and reference samples (for KS-test)."""
    stats: dict = {}
    for col in FEATURE_COLS:
        series = X[col].astype(float)
        entry: dict = {
            "mean": round(float(series.mean()), 6),
            "std": round(float(series.std()), 6),
        }
        if col in MONITORED_CONTINUOUS:
            arr = series.to_numpy()
            edges = np.quantile(arr, np.linspace(0.0, 1.0, 11))
            edges = np.unique(edges)
            if len(edges) >= 3:
                counts, _ = np.histogram(arr, bins=edges)
                probs = np.clip(counts / max(1, len(arr)), 1e-4, None)
                probs = probs / probs.sum()
                entry["bin_edges"] = [round(float(v), 6) for v in edges]
                entry["bin_probs"] = [round(float(v), 6) for v in probs]
            sample_idx = np.linspace(0, len(arr) - 1, num=min(300, len(arr)), dtype=int)
            entry["reference_sample"] = [round(float(arr[i]), 6) for i in sample_idx]
        stats[col] = entry
    return stats


def train_and_evaluate() -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    df, data_source = load_training_data()
    print(f"Training on '{data_source}' dataset ({len(df)} rows)")

    X = df[FEATURE_COLS]
    y = df["target_return"]

    tscv = TimeSeriesSplit(n_splits=5)
    fold_rmses, fold_maes, fold_dir_accs, fold_metrics = [], [], [], []
    ridge_rmses, ridge_maes = [], []
    zero_rmses, zero_maes = [], []
    oof_X_frames, oof_y_parts, oof_pred_parts = [], [], []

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
        oof_X_frames.append(X_val)
        oof_y_parts.append(y_val_arr)
        oof_pred_parts.append(preds)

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

    oof_X = pd.concat(oof_X_frames, ignore_index=True)
    oof_y = np.concatenate(oof_y_parts)
    oof_preds = np.concatenate(oof_pred_parts)
    oof_ts = (
        pd.concat([df["timestamp"].iloc[val_idx] for _, val_idx in tscv.split(X)], ignore_index=True)
        if "timestamp" in df.columns
        else None
    )

    all_residuals = oof_y - oof_preds
    interval_quantiles = {
        "q05": round(float(np.quantile(all_residuals, 0.05)), 6),
        "q95": round(float(np.quantile(all_residuals, 0.95)), 6),
    }
    backtest_summary, backtest_curve = run_oof_backtest(oof_X, oof_y, oof_preds, timestamps_oof=oof_ts)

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

    baseline = {
        "data_source": data_source,
        "num_rows": int(len(df)),
        "cv_mean_rmse": baseline_comparison["xgboost"]["cv_rmse"],
        "cv_mean_mae": baseline_comparison["xgboost"]["cv_mae"],
        "directional_accuracy_pct": round(float(np.mean(fold_dir_accs)), 2),
        "interval_quantiles": interval_quantiles,
        "baseline_comparison": baseline_comparison,
        "backtest_summary": backtest_summary,
        "backtest_curve": backtest_curve,
        "fold_metrics": fold_metrics,
        "feature_importances": importances,
        "feature_stats": build_distribution_baseline(X),
    }
    with open(ARTIFACTS_DIR / "drift_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)

    print(
        f"\nSaved model & drift baseline ({data_source}). Mean CV RMSE: {baseline['cv_mean_rmse']} | "
        f"RiskPulse Backtest Sharpe: {backtest_summary['riskpulse_gated']['annualized_sharpe']}"
    )


if __name__ == "__main__":
    train_and_evaluate()
