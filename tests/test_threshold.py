"""
tests/test_threshold.py
Asserts that one unified decision threshold constant is defined and used everywhere.
"""
import inspect
from src.config import DECISION_THRESHOLD, SCORE_THRESHOLD
from src.inference import infer_loan_decision
from src.xai_engine import generate_counterfactuals

def test_decision_threshold_constant():
    assert DECISION_THRESHOLD == 0.51
    assert SCORE_THRESHOLD == 0.51

def test_infer_loan_decision_default_threshold():
    sig = inspect.signature(infer_loan_decision)
    assert sig.parameters["threshold"].default == DECISION_THRESHOLD

def test_generate_counterfactuals_default_threshold():
    sig = inspect.signature(generate_counterfactuals)
    assert sig.parameters["threshold"].default == DECISION_THRESHOLD
