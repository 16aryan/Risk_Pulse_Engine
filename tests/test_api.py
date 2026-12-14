import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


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
    assert "features" in body
    assert len(body["features"]) == 5
    assert "fold_metrics" in body
    assert "feature_importances" in body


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
    assert low_res.json()["risk_regime"] == "LOW"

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
