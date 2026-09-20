"""
tests/test_deletion_auc.py
Verifies deletion curve AUC calculation against an analytical hand-computed example.
"""
import numpy as np
from src.xai_engine import normalize

def test_hand_computed_deletion_auc():
    # Initial prediction = 0.8
    # 3 features removed step-by-step: predictions = [0.5, 0.3, 0.1]
    initial_score = 0.8
    del_scores = [initial_score, 0.5, 0.3, 0.1]
    
    # Trapezoid rule over fraction of features removed [0, 1]
    x_fractions = np.linspace(0, 1, len(del_scores)) # [0.0, 1/3, 2/3, 1.0]
    computed_auc = np.trapz(del_scores, x_fractions)
    
    # Hand-computed:
    # Int 1: (0.8 + 0.5)/2 * (1/3) = 1.3 / 6
    # Int 2: (0.5 + 0.3)/2 * (1/3) = 0.8 / 6
    # Int 3: (0.3 + 0.1)/2 * (1/3) = 0.4 / 6
    # Sum: 2.5 / 6 = 5 / 12
    expected_auc = 5.0 / 12.0
    
    assert np.isclose(computed_auc, expected_auc, atol=1e-6)
    
    # Faithfulness score calculation
    faithfulness = 1.0 - normalize(computed_auc, 0.0, 1.0)
    expected_faithfulness = 1.0 - expected_auc
    assert np.isclose(faithfulness, expected_faithfulness, atol=1e-6)

def test_relative_faithfulness_hand_computed():
    """
    v2 faithfulness: (auc_random - auc_shap) / auc_random
    Hand computation:
    Suppose auc_random = 0.50 and auc_shap = 0.20.
    Relative faithfulness = (0.50 - 0.20) / 0.50 = 0.60
    """
    from src.xai_engine import compute_faithfulness
    
    auc_random = 0.50
    auc_shap = 0.20
    faithfulness = compute_faithfulness(auc_shap, auc_random, version="v2")
    expected = (0.50 - 0.20) / 0.50
    assert np.isclose(faithfulness, expected, atol=1e-6)

