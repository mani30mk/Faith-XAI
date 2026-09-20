"""
tests/test_trust_score.py
Tests compute_trust_score boundaries, v2 faithfulness, and v1 backward compatibility.
"""
import numpy as np
from src.xai_engine import compute_trust_score, compute_faithfulness


# ============================================================
# V2 Faithfulness Tests
# ============================================================

def test_faithfulness_v2_shap_better_than_random():
    """SHAP deletion AUC < random AUC -> positive faithfulness."""
    f = compute_faithfulness(auc_shap=0.3, auc_random=0.5, version="v2")
    assert np.isclose(f, 0.4, atol=1e-6)


def test_faithfulness_v2_shap_equals_random():
    """SHAP ordering no better than random -> faithfulness = 0."""
    f = compute_faithfulness(auc_shap=0.5, auc_random=0.5, version="v2")
    assert np.isclose(f, 0.0, atol=1e-6)


def test_faithfulness_v2_shap_worse_than_random_clipped():
    """SHAP ordering worse than random -> clipped to 0."""
    f = compute_faithfulness(auc_shap=0.6, auc_random=0.5, version="v2")
    assert f == 0.0


def test_faithfulness_v2_perfect():
    """SHAP deletion AUC = 0, random AUC = 0.5 -> faithfulness = 1.0."""
    f = compute_faithfulness(auc_shap=0.0, auc_random=0.5, version="v2")
    assert np.isclose(f, 1.0, atol=1e-6)


def test_faithfulness_v2_zero_random_auc():
    """Degenerate case: random AUC = 0 -> faithfulness = 0 (safe division)."""
    f = compute_faithfulness(auc_shap=0.3, auc_random=0.0, version="v2")
    assert f == 0.0


# ============================================================
# V2 Trust Score Tests
# ============================================================

def test_trust_score_v2_combined():
    """V2 trust = 0.5 * faithfulness + 0.5 * robustness."""
    res = compute_trust_score(
        auc_del=0.3, auc_random=0.5, robustness_v2=0.8, version="v2"
    )
    expected_faith = (0.5 - 0.3) / 0.5  # 0.4
    expected_trust = 0.5 * 0.4 + 0.5 * 0.8  # 0.6
    assert np.isclose(res["faithfulness_score"], expected_faith, atol=1e-6)
    assert np.isclose(res["robustness_score"], 0.8, atol=1e-6)
    assert np.isclose(res["trust_score"], expected_trust, atol=1e-6)
    assert res["trust_label"] == "MEDIUM TRUST"


def test_trust_score_v2_high_trust():
    """V2 with faithfulness=0.8, robustness=0.9 -> HIGH TRUST."""
    # auc_shap = 0.1, auc_random = 0.5 -> faithfulness = 0.8
    res = compute_trust_score(
        auc_del=0.1, auc_random=0.5, robustness_v2=0.9, version="v2"
    )
    expected_trust = 0.5 * 0.8 + 0.5 * 0.9  # 0.85
    assert np.isclose(res["trust_score"], expected_trust, atol=1e-6)
    assert res["trust_label"] == "HIGH TRUST"


# ============================================================
# V1 Backward Compatibility Tests
# ============================================================

def test_trust_score_v1_unchanged():
    """Explicitly passing version='v1' should use the old formula."""
    res = compute_trust_score(auc_del=0.20, sensitivity=0.20, version="v1")
    assert np.isclose(res["faithfulness_score"], 0.80, atol=1e-6)
    assert np.isclose(res["robustness_score"], 0.80, atol=1e-6)
    assert round(res["trust_score"], 2) == 0.80
    assert res["trust_label"] == "HIGH TRUST"


def test_trust_score_v1_boundary_medium():
    """V1 medium boundary check."""
    res = compute_trust_score(auc_del=0.21, sensitivity=0.21, version="v1")
    assert round(res["trust_score"], 2) == 0.79
    assert res["trust_label"] == "MEDIUM TRUST"


def test_trust_score_v1_boundary_low():
    """V1 low boundary check."""
    res = compute_trust_score(auc_del=0.41, sensitivity=0.41, version="v1")
    assert round(res["trust_score"], 2) == 0.59
    assert res["trust_label"] == "LOW TRUST"


def test_sensitivity_above_one_v1_clamped():
    """V1: sensitivity > 1.0 should clip robustness to 0."""
    res = compute_trust_score(auc_del=0.5, sensitivity=1.5, version="v1")
    assert res["robustness_score"] == 0.0
    assert res["faithfulness_score"] == 0.5
    assert res["trust_score"] == 0.25
    assert res["trust_label"] == "LOW TRUST"
