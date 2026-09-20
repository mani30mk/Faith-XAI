"""
tests/test_trust_score.py
Tests compute_trust_score boundaries and clamping behaviour.
"""
from src.xai_engine import compute_trust_score

def test_trust_score_boundary_high():
    # Trust = 0.80 -> HIGH TRUST
    # faithfulness = 0.80 (auc_del = 0.20), sensitivity = 0.20 (robustness = 0.80) -> mean = 0.80
    res = compute_trust_score(auc_del=0.20, sensitivity=0.20)
    assert round(res["trust_score"], 2) == 0.80
    assert res["trust_label"] == "HIGH TRUST"

def test_trust_score_boundary_medium():
    # Trust = 0.79 -> MEDIUM TRUST
    # faithfulness = 0.79 (auc_del = 0.21), sensitivity = 0.21 (robustness = 0.79) -> mean = 0.79
    res = compute_trust_score(auc_del=0.21, sensitivity=0.21)
    assert round(res["trust_score"], 2) == 0.79
    assert res["trust_label"] == "MEDIUM TRUST"

    # Trust = 0.60 -> MEDIUM TRUST
    res_60 = compute_trust_score(auc_del=0.40, sensitivity=0.40)
    assert round(res_60["trust_score"], 2) == 0.60
    assert res_60["trust_label"] == "MEDIUM TRUST"

def test_trust_score_boundary_low():
    # Trust = 0.59 -> LOW TRUST
    # faithfulness = 0.59 (auc_del = 0.41), sensitivity = 0.41 (robustness = 0.59) -> mean = 0.59
    res = compute_trust_score(auc_del=0.41, sensitivity=0.41)
    assert round(res["trust_score"], 2) == 0.59
    assert res["trust_label"] == "LOW TRUST"

def test_sensitivity_above_one_clamped_to_zero_robustness():
    # If sensitivity > 1.0 (e.g. 1.5), robustness should clip to 0.0
    res = compute_trust_score(auc_del=0.5, sensitivity=1.5)
    assert res["robustness_score"] == 0.0
    assert res["faithfulness_score"] == 0.5
    assert res["trust_score"] == 0.25
    assert res["trust_label"] == "LOW TRUST"
