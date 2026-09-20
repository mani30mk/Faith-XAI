"""
tests/test_counterfactuals.py
Tests counterfactual generation logic: search caps, early stop, dependent field scaling, and fallback.
"""
from unittest.mock import MagicMock
import numpy as np
from src.xai_engine import generate_counterfactuals

def test_counterfactual_fallback_when_none_found():
    # Mock a model that always predicts 0.95 (High Risk, never drops below 0.15)
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.95]])
    
    mock_scaler = MagicMock()
    mock_scaler.transform.return_value = np.zeros((1, 8))
    mock_encoders = {c: MagicMock(transform=lambda x: [0]) for c in [
        "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
        "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "NAME_FAMILY_STATUS"
    ]}
    mock_imp_num = MagicMock(transform=lambda x: x)
    mock_imp_cat = MagicMock(transform=lambda x: x, statistics_=["0"]*7)

    user_input = {
        "NAME_CONTRACT_TYPE": "Cash loans",
        "CODE_GENDER": "M",
        "FLAG_OWN_CAR": "N",
        "FLAG_OWN_REALTY": "Y",
        "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_INCOME_TYPE": "Working",
        "NAME_FAMILY_STATUS": "Married",
        "AMT_INCOME_TOTAL": 100000,
        "AMT_CREDIT": 500000,
        "AMT_ANNUITY": 25000,
        "AMT_GOODS_PRICE": 400000,
        "DAYS_BIRTH": -14600,
        "DAYS_EMPLOYED": -1825,
        "EXT_SOURCE_2": 0.3,
        "EXT_SOURCE_3": 0.3
    }

    cfs = generate_counterfactuals(
        user_input, mock_model, mock_scaler, mock_encoders,
        mock_imp_num, mock_imp_cat, threshold=0.15
    )
    assert len(cfs) == 1
    assert "No simple changes found" in cfs[0]

def test_counterfactual_stops_at_first_success():
    # Mock model predicts 0.10 on the first income check
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.10]])
    
    mock_scaler = MagicMock()
    mock_scaler.transform.return_value = np.zeros((1, 8))
    mock_encoders = {c: MagicMock(transform=lambda x: [0]) for c in [
        "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
        "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "NAME_FAMILY_STATUS"
    ]}
    mock_imp_num = MagicMock(transform=lambda x: x)
    mock_imp_cat = MagicMock(transform=lambda x: x, statistics_=["0"]*7)

    user_input = {
        "AMT_INCOME_TOTAL": 100000,
        "AMT_CREDIT": 500000,
        "AMT_ANNUITY": 25000,
        "AMT_GOODS_PRICE": 450000,
        "DAYS_BIRTH": -14600,
        "DAYS_EMPLOYED": -1825,
        "EXT_SOURCE_2": 0.3,
        "EXT_SOURCE_3": 0.3
    }

    cfs = generate_counterfactuals(
        user_input, mock_model, mock_scaler, mock_encoders,
        mock_imp_num, mock_imp_cat, threshold=0.15
    )
    # Both income and credit searches stop on step 1 (pct=10%)
    assert any("Increase Income to 110000 (+10%)" in c for c in cfs)
