"""
tests/test_privacy.py
Verifies that no applicant request inputs are written to log files or the feedback log,
confirming the banner: "Research demo. Not for real credit decisions. No personal data is stored."
"""
import os
import json
import logging
import pytest
from app import app, initialize

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

@pytest.fixture(scope="module")
def client():
    initialize()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

def test_no_personal_data_logged_or_persisted(client, caplog):
    """
    Asserts that sensitive applicant request inputs are never written to
    logger outputs or the feedback_log.jsonl file.
    """
    sensitive_payload = {
        "contract_type": "Cash loans",
        "gender": "M",
        "own_car": "Y",
        "own_realty": "Y",
        "education": "Higher education",
        "income_type": "Working",
        "family_status": "Married",
        "income": 987654.0,       # Unique sentinel value
        "credit": 543210.0,       # Unique sentinel value
        "annuity": 29876.0,       # Unique sentinel value
        "goods_price": 498765.0,  # Unique sentinel value
        "age": 47,                # Unique sentinel value
        "years_employed": 19.5,   # Unique sentinel value
        "ext_source_2": 0.6543,
        "ext_source_3": 0.5432
    }

    sentinel_strings = ["987654", "543210", "29876", "498765", "0.6543", "0.5432"]

    with caplog.at_level(logging.DEBUG):
        # 1. Test /predict
        res_pred = client.post('/predict', json=sensitive_payload)
        assert res_pred.status_code == 200

        # 2. Test /explain
        res_exp = client.post('/explain', json=sensitive_payload)
        assert res_exp.status_code == 200

        # 3. Test /feedback
        feedback_payload = {
            "confidence": 5,
            "understanding": 5,
            "actionability": 4
        }
        res_fb = client.post('/feedback', json=feedback_payload)
        assert res_fb.status_code == 200

    # Verify captured logs contain NO sentinel applicant data
    log_text = caplog.text
    for sentinel in sentinel_strings:
        assert sentinel not in log_text, (
            f"Privacy violation: Found sensitive applicant input '{sentinel}' in logs!\n"
            f"Log output:\n{log_text}"
        )

    # Verify models/feedback_log.jsonl contains NO sentinel applicant data
    feedback_log_path = os.path.join(PROJECT_ROOT, "models", "feedback_log.jsonl")
    if os.path.exists(feedback_log_path):
        with open(feedback_log_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                # Ensure record contains only feedback ratings and metadata
                allowed_keys = {"timestamp", "confidence", "trust", "understanding", "actionability", "quality_score"}
                assert set(record.keys()).issubset(allowed_keys), (
                    f"Unexpected keys in feedback log: {set(record.keys()) - allowed_keys}"
                )
                for sentinel in sentinel_strings:
                    assert sentinel not in line, (
                        f"Privacy violation: Found sentinel '{sentinel}' in feedback log: {line}"
                    )


def test_feedback_disabled_returns_403(client, monkeypatch):
    """Verify that FEEDBACK_ENABLED=false disables the /feedback endpoint with 403."""
    monkeypatch.setenv("FEEDBACK_ENABLED", "false")
    feedback_payload = {
        "confidence": 5,
        "understanding": 5,
        "actionability": 4
    }
    res = client.post('/feedback', json=feedback_payload)
    assert res.status_code == 403
    data = res.get_json()
    assert data["success"] is False
    assert "disabled" in data["error"]


def test_audit_mode_disabled_falls_back_to_served(client, monkeypatch):
    """Verify that AUDIT_MODE_ENABLED=false forces ?mode=audit to fall back to 'served'."""
    monkeypatch.setenv("AUDIT_MODE_ENABLED", "false")
    payload = {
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
        "ext_source_3": 0.5
    }
    res = client.post('/explain?mode=audit', json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["mode"] == "served"

