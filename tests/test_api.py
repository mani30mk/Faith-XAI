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
    assert "faithfulness_percentile" in data_exp
    assert "top3_stability_sigma_010" in data_exp
    assert "faithfulness" in data_exp
    assert "robustness" in data_exp
    assert "deletion_curve" in data_exp
    assert len(data_exp["deletion_curve"]) == 16
    assert "random_deletion_curve" in data_exp
    assert len(data_exp["random_deletion_curve"]) == 16
    assert "auc_deletion" in data_exp
    assert "auc_random" in data_exp
    assert 0.0 <= data_exp["auc_deletion"] <= 1.0
    assert 0.0 <= data_exp["auc_random"] <= 1.0
    assert "deletion_features_ordered" in data_exp
    assert len(data_exp["deletion_features_ordered"]) == 15

def test_deletion_curve_properties(client):
    """Verify that deletion curve starts at the initial prediction score and stays within [0, 1]."""
    payload = {
        "income": 150000,
        "credit": 400000,
        "annuity": 20000,
        "goods_price": 380000,
        "age": 32,
        "years_employed": 6,
        "ext_source_2": 0.6,
        "ext_source_3": 0.5
    }
    res = client.post('/predict', json=payload)
    assert res.status_code == 200
    data = res.get_json()
    del_curve = data["deletion_curve"]
    rand_curve = data["random_deletion_curve"]

    # Trajectory length is 16 (step 0 = initial, steps 1..15 = feature removals)
    assert len(del_curve) == 16
    assert len(rand_curve) == 16

    # First point should match the raw prediction score
    assert abs(del_curve[0] - data["risk_score"]) < 1e-3
    assert abs(rand_curve[0] - data["risk_score"]) < 1e-3

    # All points should be bounded probabilities in [0, 1]
    for s in del_curve:
        assert 0.0 <= s <= 1.0
    for s in rand_curve:
        assert 0.0 <= s <= 1.0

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
    assert res1["faithfulness_percentile"] == res2["faithfulness_percentile"]
    assert res1["top3_stability_sigma_010"] == res2["top3_stability_sigma_010"]


@pytest.mark.slow
def test_explainer_multi_applicant_reproducibility(client):
    """
    Verifies reproducibility across multiple distinct applicant profiles (Check 3).
    Ensures identical SHAP rankings, faithfulness percentiles, and stability scores.
    """
    test_cases = [
        {"income": 50000, "credit": 800000, "annuity": 45000, "goods_price": 750000, "age": 22, "years_employed": 1, "ext_source_2": 0.15, "ext_source_3": 0.12},
        {"income": 350000, "credit": 200000, "annuity": 12000, "goods_price": 200000, "age": 52, "years_employed": 20, "ext_source_2": 0.75, "ext_source_3": 0.82},
        {"income": 120000, "credit": 150000, "annuity": 7500, "goods_price": 150000, "age": 29, "years_employed": 3, "ext_source_2": 0.42, "ext_source_3": 0.58},
    ]
    for payload in test_cases:
        res1 = client.post('/explain', json=payload).get_json()
        res2 = client.post('/explain', json=payload).get_json()
        assert res1["top_features"] == res2["top_features"]
        assert res1["faithfulness_percentile"] == res2["faithfulness_percentile"]
        assert res1["top3_stability_sigma_010"] == res2["top3_stability_sigma_010"]


def test_explain_modes(client):
    payload = {
        "income": 180000,
        "credit": 450000,
        "annuity": 22000,
        "goods_price": 400000,
        "age": 35,
        "years_employed": 8,
        "ext_source_2": 0.65,
        "ext_source_3": 0.55
    }
    # Default mode is served
    res_def = client.post('/explain', json=payload).get_json()
    assert res_def["mode"] == "served"
    assert "faithfulness_percentile" in res_def
    assert "top3_stability_sigma_010" in res_def

    # Explicit ?mode=served
    res_s = client.post('/explain?mode=served', json=payload).get_json()
    assert res_s["mode"] == "served"


@pytest.mark.slow
def test_explain_mode_audit(client):
    payload = {
        "income": 180000,
        "credit": 450000,
        "annuity": 22000,
        "goods_price": 400000,
        "age": 35,
        "years_employed": 8,
        "ext_source_2": 0.65,
        "ext_source_3": 0.55
    }
    res_a = client.post('/explain?mode=audit', json=payload).get_json()
    assert res_a["mode"] == "audit"
    assert "faithfulness_percentile" in res_a
    assert "top3_stability_sigma_010" in res_a


