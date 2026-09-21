"""
tests/test_frontend_api_alignment.py
Automated tests for front-end & API alignment:
1. Verifies no "TRUST", "0.15", or "0.55" in templates or JS.
2. Verifies /predict fields agree (decision, risk_score, probability, threshold, calibrated_threshold).
3. Verifies calibrated field equals Platt(raw) * 100.
4. Verifies raw 0.51 gives ~8.9% (~8.87%).
5. Unit-tests JS formatters including the ordinal function for 1, 2, 3, 11, 12, 13, 21, 22, 82, 95.
"""
import os
import re
import shutil
import subprocess
import joblib
import numpy as np
import pytest

from app import app, initialize
from src.config import DECISION_THRESHOLD, CALIBRATED_THRESHOLD

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

@pytest.fixture(scope="module")
def client():
    initialize()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_no_trust_015_055_in_templates_or_js():
    """Verify that templates and JS do not contain 'TRUST', '0.15', or '0.55'."""
    files_to_check = [
        os.path.join(PROJECT_ROOT, "templates", "index.html"),
        os.path.join(PROJECT_ROOT, "static", "js", "main.js"),
    ]

    for file_path in files_to_check:
        assert os.path.exists(file_path), f"Missing file: {file_path}"
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check for legacy thresholds
        assert "0.15" not in content, f"Found deprecated '0.15' in {file_path}"
        assert "0.55" not in content, f"Found deprecated '0.55' in {file_path}"

        # Check for 'TRUST' (case-insensitive search for 'trust')
        trust_matches = re.findall(r"\btrust\b|\btrustworthy\b", content, flags=re.IGNORECASE)
        assert len(trust_matches) == 0, f"Found trust wording in {file_path}: {trust_matches}"


def test_predict_fields_agree(client):
    """Verify /predict returns all expected fields and they agree with each other."""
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

    res = client.post('/predict', json=valid_payload)
    assert res.status_code == 200
    data = res.get_json()

    assert data["success"] is True
    assert "risk_score" in data
    assert "probability" in data
    assert "calibrated_default_probability_pct" in data
    assert "threshold" in data
    assert "calibrated_threshold" in data

    # Threshold checks
    assert data["threshold"] == DECISION_THRESHOLD
    assert data["calibrated_threshold"] == CALIBRATED_THRESHOLD

    # Risk score and probability agreement
    risk_score = data["risk_score"]
    assert data["probability"] == round(risk_score * 100, 2)

    # Decision agreement
    expected_decision = "High Risk" if risk_score >= data["threshold"] else "Low Risk"
    assert data["decision"] == expected_decision


def test_calibrated_field_equals_platt_times_100(client):
    """Verify that calibrated_default_probability_pct equals Platt(raw) * 100."""
    platt_path = os.path.join(PROJECT_ROOT, "models", "calibrator_platt.joblib")
    assert os.path.exists(platt_path), f"Missing calibrator at {platt_path}"
    calibrator_platt = joblib.load(platt_path)

    valid_payload = {
        "contract_type": "Cash loans",
        "gender": "M",
        "own_car": "N",
        "own_realty": "Y",
        "education": "Higher education",
        "income_type": "Working",
        "family_status": "Married",
        "income": 120000,
        "credit": 500000,
        "annuity": 25000,
        "goods_price": 450000,
        "age": 40,
        "years_employed": 5,
        "ext_source_2": 0.45,
        "ext_source_3": 0.35
    }

    res = client.post('/predict', json=valid_payload)
    assert res.status_code == 200
    data = res.get_json()

    raw_score = data["risk_score"]
    expected_cal_prob = float(calibrator_platt.predict_proba(np.array([[raw_score]]))[:, 1][0])
    expected_cal_prob_pct = round(expected_cal_prob * 100, 2)

    assert data["calibrated_default_probability_pct"] == expected_cal_prob_pct


def test_raw_051_gives_approx_8_9_percent():
    """Verify that raw score 0.51 gives ~8.9% calibrated default probability."""
    platt_path = os.path.join(PROJECT_ROOT, "models", "calibrator_platt.joblib")
    calibrator_platt = joblib.load(platt_path)

    prob_051 = float(calibrator_platt.predict_proba(np.array([[0.51]]))[:, 1][0])
    prob_051_pct = prob_051 * 100

    # Platt(0.51) is 0.088741 (~8.87% / ~8.9%)
    assert abs(prob_051_pct - 8.8741) < 0.1, f"Expected ~8.87%, got {prob_051_pct:.4f}%"
    assert round(prob_051_pct, 1) == 8.9


def test_ordinal_suffix_python():
    """Test ordinal suffix logic on required numbers: 1, 2, 3, 11, 12, 13, 21, 22, 82, 95."""
    test_cases = {
        1: "1st",
        2: "2nd",
        3: "3rd",
        4: "4th",
        11: "11th",
        12: "12th",
        13: "13th",
        21: "21st",
        22: "22nd",
        23: "23rd",
        82: "82nd",
        95: "95th",
    }

    def py_ordinal(n):
        if 11 <= (n % 100) <= 13:
            return f"{n}th"
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suffix}"

    for num, expected in test_cases.items():
        assert py_ordinal(num) == expected, f"Python ordinal failed for {num}: expected {expected}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_node_ordinal_suffix_and_js_formatters():
    """Test getOrdinalSuffix directly in Node.js against static/js/main.js."""
    node_cmd = [
        "node", "-e",
        """
        const { getOrdinalSuffix } = require('./static/js/main.js');
        const cases = {1:'1st', 2:'2nd', 3:'3rd', 11:'11th', 12:'12th', 13:'13th', 21:'21st', 22:'22nd', 82:'82nd', 95:'95th'};
        for (const [n, exp] of Object.entries(cases)) {
            const actual = getOrdinalSuffix(parseInt(n));
            if (actual !== exp) {
                console.error(`Mismatch for ${n}: got ${actual}, expected ${exp}`);
                process.exit(1);
            }
        }
        console.log('All ordinal test cases passed in Node.js!');
        """
    ]
    result = subprocess.run(node_cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, f"Node.js ordinal test failed: {result.stderr}"
    assert "All ordinal test cases passed" in result.stdout


def test_main_js_contains_no_numeric_threshold_default():
    """Verify that main.js contains no hardcoded numeric threshold defaults (0.51, 0.088741, 0.15, 0.55)."""
    js_path = os.path.join(PROJECT_ROOT, "static", "js", "main.js")
    with open(js_path, "r", encoding="utf-8") as f:
        content = f.read()

    forbidden_thresholds = ["0.51", "0.088741", "0.15", "0.55"]
    for num in forbidden_thresholds:
        assert num not in content, (
            f"Found hardcoded threshold '{num}' in main.js! "
            f"Thresholds must be read dynamically from the API response."
        )


def test_feedback_endpoint_confidence(client):
    """Verify that POST /feedback accepts confidence rating and returns quality_score."""
    payload = {
        "confidence": 4,
        "understanding": 5,
        "actionability": 3
    }
    res = client.post('/feedback', json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["success"] is True
    assert data["quality_score"] == 4.0


def test_calibrator_on_raw_051_and_08966_matches_predict(client):
    """
    Calls calibrator on raw 0.51 and 0.8966 through the same function app.py uses,
    and asserts they match the values returned by /predict.
    """
    from unittest.mock import patch
    import app as app_module
    from app import calibrate_probability

    cal_051 = calibrate_probability(0.51)
    cal_08966 = calibrate_probability(0.8966)

    # 0.51 gives 8.87%, 0.8966 gives 42.44%
    assert cal_051 == 8.87
    assert cal_08966 == 42.44

    valid_payload = {
        "contract_type": "Cash loans",
        "gender": "M",
        "own_car": "N",
        "own_realty": "Y",
        "education": "Higher education",
        "income_type": "Working",
        "family_status": "Married",
        "income": 100000,
        "credit": 500000,
        "annuity": 25000,
        "goods_price": 450000,
        "age": 35,
        "years_employed": 5,
        "ext_source_2": 0.5,
        "ext_source_3": 0.5,
        "include_explanation": False
    }

    # Verify when model predicts raw 0.51, /predict returns cal_051 (8.87%)
    with patch.object(app_module.model, "predict", return_value=np.array([[0.51]], dtype=np.float32)):
        res = client.post('/predict', json=valid_payload)
        assert res.status_code == 200
        data = res.get_json()
        assert data["risk_score"] == 0.51
        assert data["calibrated_default_probability_pct"] == cal_051

    # Verify when model predicts raw 0.8966, /predict returns cal_08966 (42.44%)
    with patch.object(app_module.model, "predict", return_value=np.array([[0.8966]], dtype=np.float32)):
        res = client.post('/predict', json=valid_payload)
        assert res.status_code == 200
        data = res.get_json()
        assert data["risk_score"] == 0.8966
        assert data["calibrated_default_probability_pct"] == cal_08966


def test_model_explanation_text_format():
    """Verify generate_text_explanation includes display names, input values, and signed SHAP values."""
    import pandas as pd
    from src.report import generate_text_explanation

    df = pd.DataFrame([
        {"feature": "EXT_SOURCE_3", "shap_value": 0.22, "abs": 0.22},
        {"feature": "AMT_INCOME_TOTAL", "shap_value": -0.15, "abs": 0.15},
    ])
    user_input = {
        "EXT_SOURCE_3": 0.10,
        "AMT_INCOME_TOTAL": 100000
    }

    texts = generate_text_explanation(df, user_input=user_input)
    assert len(texts) == 2
    assert texts[0] == "External Score 3 (0.10) raises the risk score by 0.22."
    assert texts[1] == "Income (100,000) lowers the risk score by 0.15."


def test_counterfactual_ranges_in_response(client):
    """Verify that /predict returns counterfactual_ranges from CF_CONFIG."""
    from src.config import CF_CONFIG
    valid_payload = {
        "contract_type": "Cash loans",
        "gender": "M",
        "own_car": "N",
        "own_realty": "Y",
        "education": "Higher education",
        "income_type": "Working",
        "family_status": "Married",
        "income": 100000,
        "credit": 500000,
        "annuity": 25000,
        "goods_price": 450000,
        "age": 35,
        "years_employed": 5,
        "ext_source_2": 0.5,
        "ext_source_3": 0.5,
        "include_explanation": False
    }
    res = client.post('/predict', json=valid_payload)
    assert res.status_code == 200
    data = res.get_json()
    assert "counterfactual_ranges" in data
    assert data["counterfactual_ranges"] == CF_CONFIG


