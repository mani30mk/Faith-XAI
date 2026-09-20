"""
tests/test_api.py
API integration tests testing /health, /predict, /explain, and input validation 400 responses.
"""
import pytest
from app import app, initialize
from src.config import DECISION_THRESHOLD

@pytest.fixture(scope="module")
def client():
    # Ensure model and explainer are initialized once
    initialize()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

def test_health_endpoint(client):
    res = client.get('/health')
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["decision_threshold"] == DECISION_THRESHOLD

def test_predict_missing_field_returns_400(client):
    # Missing required field 'income'
    bad_payload = {
        "credit": 500000,
        "age": 30
    }
    res = client.post('/predict', json=bad_payload)
    assert res.status_code == 400
    data = res.get_json()
    assert data["success"] is False
    assert "Missing required field" in data["error"]

def test_predict_invalid_range_returns_400(client):
    # Invalid age (< 18)
    bad_payload = {
        "income": 100000,
        "credit": 500000,
        "annuity": 25000,
        "goods_price": 450000,
        "age": 10,
        "years_employed": 5,
        "ext_source_2": 0.5,
        "ext_source_3": 0.5
    }
    res = client.post('/predict', json=bad_payload)
    assert res.status_code == 400
    data = res.get_json()
    assert data["success"] is False
    assert "between 18 and 100" in data["error"]

def test_predict_and_explain_happy_path(client):
    valid_payload = {
        "contract_type": "Cash loans",
        "gender": "M",
        "own_car": "N",
        "own_realty": "Y",
        "education": "Higher education",
        "income_type": "Working",
        "family_status": "Married",
        "income": 180000,
        "credit": 450000,
        "annuity": 22000,
        "goods_price": 400000,
        "age": 35,
        "years_employed": 8,
        "ext_source_2": 0.65,
        "ext_source_3": 0.55
    }
    
    # 1. Test /predict
    res_pred = client.post('/predict', json=valid_payload)
    assert res_pred.status_code == 200
    data_pred = res_pred.get_json()
    assert data_pred["success"] is True
    assert data_pred["decision"] in ["High Risk", "Low Risk"]
    assert "probability" in data_pred

    # 2. Test /explain
    res_exp = client.post('/explain', json=valid_payload)
    assert res_exp.status_code == 200
    data_exp = res_exp.get_json()
    assert data_exp["success"] is True
    assert "top_features" in data_exp
    assert "trust_score" in data_exp
    assert "faithfulness" in data_exp
    assert "robustness" in data_exp

def test_explainer_reproducibility(client):
    # Two calls on the same input must return identical SHAP feature rankings (Phase 2.4)
    payload = {
        "income": 200000,
        "credit": 500000,
        "annuity": 25000,
        "goods_price": 450000,
        "age": 40,
        "years_employed": 10,
        "ext_source_2": 0.7,
        "ext_source_3": 0.6
    }
    res1 = client.post('/explain', json=payload).get_json()
    res2 = client.post('/explain', json=payload).get_json()
    
    assert res1["top_features"] == res2["top_features"]
    assert res1["trust_score"] == res2["trust_score"]
