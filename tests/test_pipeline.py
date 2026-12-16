import numpy as np
import pandas as pd
from data_engineering.fetch_real_data import compute_rsi
from ml_pipeline.train import (
    FEATURE_COLS,
    build_distribution_baseline,
    compute_backtest_metrics,
    compute_directional_accuracy,
    generate_training_data,
    load_training_data,
)


def test_compute_rsi_bounds():
    prices = pd.Series([100.0 + i for i in range(40)])
    rsi = compute_rsi(prices, window=14)
    assert len(rsi) == 40
    assert (rsi >= 0.0).all() and (rsi <= 100.0).all()
    assert rsi.iloc[-1] > 70.0


def test_generate_training_data_schema():
    df = generate_training_data(n_rows=100, seed=7)
    assert len(df) == 100
    for col in FEATURE_COLS + ["target_return"]:
        assert col in df.columns
    assert set(df["extreme_gust_or_infra_flag"].unique()).issubset({0, 1})
    assert set(df["extreme_precip_or_supply_flag"].unique()).issubset({0, 1})


def test_load_training_data_fallback(tmp_path, monkeypatch):
    missing_csv = tmp_path / "does_not_exist.csv"
    monkeypatch.setattr("ml_pipeline.train.REAL_DATA_PATH", missing_csv)
    df, source = load_training_data(n_rows=80, seed=1)
    assert source == "synthetic"
    assert len(df) == 80


def test_compute_directional_accuracy():
    y_true = np.array([0.01, -0.02, 0.03, -0.01])
    y_pred = np.array([0.005, -0.01, -0.002, -0.03])
    assert compute_directional_accuracy(y_true, y_pred) == 75.0


def test_backtest_and_distribution_baseline():
    rets = np.array([0.01, -0.02, 0.015, 0.005])
    bt = compute_backtest_metrics(rets)
    assert bt["max_drawdown_pct"] <= 0.0
    assert "annualized_sharpe" in bt

    df = generate_training_data(n_rows=120, seed=3)
    stats = build_distribution_baseline(df[FEATURE_COLS])
    assert "bin_edges" in stats["rolling_volatility_24h"]
    assert len(stats["rolling_volatility_24h"]["reference_sample"]) == 120
