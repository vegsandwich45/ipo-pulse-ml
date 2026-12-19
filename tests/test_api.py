from fastapi.testclient import TestClient
from src.api import app


client = TestClient(app)


def test_dashboard_loads() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "IPO Pulse ML" in resp.text


def test_predict_retail_hype_trap_triggers_warning() -> None:
    payload = {
        "ipo_name": "Retail Trap Test IPO",
        "issue_size": 180.0,
        "issue_price": 125.0,
        "qib": 3.94,
        "hni": 62.0,
        "rii": 58.0,
        "total_sub": 43.66,
        "nifty_30d_return": 1.5,
        "nifty_30d_vol": 13.5,
        "india_vix": 14.0,
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["primary_probability"] <= 1.0
    assert 0.0 <= data["mlp_probability"] <= 1.0
    assert len(data["shap_explanations"]) == 11
    assert any("Hype Trap" in w for w in data["warnings"])


def test_backtest_qib_guardrail_reduces_ipos() -> None:
    base = client.get("/api/backtest?model=lgbm&threshold=0.55&qib_guardrail=false").json()
    guarded = client.get("/api/backtest?model=lgbm&threshold=0.55&qib_guardrail=true").json()
    assert guarded["strategies"][2]["ipos"] <= base["strategies"][2]["ipos"]
