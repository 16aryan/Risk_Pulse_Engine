from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_critical_regime_triggered_by_dual_shocks():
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
