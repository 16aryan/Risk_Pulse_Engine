import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("db") / "test_predictions.db"
    mp = pytest.MonkeyPatch()
    mp.setenv("RISK_PULSE_DB_PATH", str(db_file))
    with TestClient(app) as test_client:
        yield test_client
    mp.undo()


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_loaded"], bool)


def test_model_info(client):
    res = client.get("/model-info")
    assert res.status_code == 200
    body = res.json()
    assert len(body["features"]) == 5
    assert "fold_metrics" in body
    assert "feature_importances" in body
    assert "baseline_comparison" in body
    assert "interval_quantiles" in body


def test_low_and_elevated_regimes(client):
    low_payload = {
        "asset_symbol": "BTC-USD",
        "close_lag_1": 95000.0,
        "rolling_volatility_24h": 0.01,
        "momentum_rsi_14": 50.0,
        "volume_zscore": 0.0,
        "extreme_gust_or_infra_flag": 0,
        "extreme_precip_or_supply_flag": 0,
    }
    low_res = client.post("/predict", json=low_payload)
    assert low_res.status_code == 200
    low_data = low_res.json()
    assert low_data["risk_regime"] == "LOW"
    assert len(low_data["price_interval_90"]) == 2
    assert low_data["price_interval_90"][0] <= low_data["price_interval_90"][1]
    assert len(low_data["feature_contributions"]) == 5

    elevated_payload = {**low_payload, "rolling_volatility_24h": 0.03}
    elevated_res = client.post("/predict", json=elevated_payload)
    assert elevated_res.status_code == 200
    assert elevated_res.json()["risk_regime"] == "ELEVATED"


def test_critical_regime_triggered_by_dual_shocks(client):
    payload = {
        "asset_symbol": "BTC-USD",
        "close_lag_1": 95000.0,
        "rolling_volatility_24h": 0.02,
        "momentum_rsi_14": 55.0,
        "volume_zscore": 1.1,
        "extreme_gust_or_infra_flag": 1,
        "extreme_precip_or_supply_flag": 1,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["risk_regime"] == "CRITICAL"
    assert len(data["active_shock_flags"]) == 2


def test_batch_score_empty_rejected(client):
    res = client.post("/batch-score", json=[])
    assert res.status_code == 400


def test_drift_check_flags_extreme_input(client):
    payload = {
        "asset_symbol": "ETH-USD",
        "close_lag_1": 3450.0,
        "rolling_volatility_24h": 0.15,
        "momentum_rsi_14": 55.0,
        "volume_zscore": 6.0,
        "extreme_gust_or_infra_flag": 0,
        "extreme_precip_or_supply_flag": 0,
    }
    res = client.post("/drift-check", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["drift_detected"] is True
    assert len(body["anomalous_zscores"]) >= 1


def test_risk_brief_and_monitoring_endpoints(client):
    payload = {
        "asset_symbol": "SOL-USD",
        "close_lag_1": 180.0,
        "rolling_volatility_24h": 0.05,
        "momentum_rsi_14": 30.0,
        "volume_zscore": 2.1,
        "extreme_gust_or_infra_flag": 1,
        "extreme_precip_or_supply_flag": 0,
    }
    brief_res = client.post("/risk-brief", json=payload)
    assert brief_res.status_code == 200
    brief = brief_res.json()
    assert brief["mode"] == "deterministic_fallback"
    assert "CRITICAL" in brief["headline"]

    hist_res = client.get("/history", params={"limit": 10})
    assert hist_res.status_code == 200
    assert len(hist_res.json()["items"]) >= 3

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    metrics = metrics_res.json()
    assert metrics["total_predictions"] >= 3
    assert "regime_counts" in metrics


def test_batch_drift_and_scenario_simulation(client):
    too_small = client.post("/batch-drift", json=[{"asset_symbol": "BTC-USD", "close_lag_1": 90000.0, "rolling_volatility_24h": 0.01, "momentum_rsi_14": 50.0, "volume_zscore": 0.0}])
    assert too_small.status_code == 400

    shifted_batch = [
        {
            "asset_symbol": "ETH-USD",
            "close_lag_1": 3400.0,
            "rolling_volatility_24h": 0.09 + i * 0.01,
            "momentum_rsi_14": 15.0 + i,
            "volume_zscore": 4.5 + i * 0.2,
            "extreme_gust_or_infra_flag": 1,
            "extreme_precip_or_supply_flag": 0,
        }
        for i in range(6)
    ]
    bdrift_res = client.post("/batch-drift", json=shifted_batch)
    assert bdrift_res.status_code == 200
    bdrift = bdrift_res.json()
    assert bdrift["sample_size"] == 6
    assert bdrift["drift_detected"] is True
    assert bdrift["features"]["rolling_volatility_24h"]["psi"] >= 0.25

    sim_res = client.post(
        "/simulate-scenario",
        json={
            "scenario_text": "ETH-USD volatility spikes to 0.07, RSI drops to 20, and supply shock triggers",
            "baseline": {
                "asset_symbol": "BTC-USD",
                "close_lag_1": 94250.0,
                "rolling_volatility_24h": 0.005,
                "momentum_rsi_14": 54.0,
                "volume_zscore": 0.2,
                "extreme_gust_or_infra_flag": 0,
                "extreme_precip_or_supply_flag": 0,
            },
        },
    )
    assert sim_res.status_code == 200
    sim = sim_res.json()
    assert sim["baseline_prediction"]["risk_regime"] == "LOW"
    assert sim["stressed_prediction"]["risk_regime"] == "CRITICAL"
    assert sim["regime_changed"] is True
    assert sim["stressed_input"]["asset_symbol"] == "ETH-USD"
