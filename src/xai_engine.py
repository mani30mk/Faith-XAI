import numpy as np
import shap
from .preprocessing import FEATURE_NAMES, NUMERICAL_COLS, CATEGORICAL_COLS, preprocess_input
from .config import (
    DECISION_THRESHOLD, TRUST_WEIGHTS, TRUST_THRESHOLDS,
    CF_CONFIG, METRIC_VERSION, logger
)

def deletion_curve(model, x, feature_order, background_mean):
    scores = []
    x = x.copy()
    
    for feat in feature_order:
        idx = FEATURE_NAMES.index(feat)
        x[0, idx] = background_mean[idx]
        score = model.predict(x, verbose=0)[0][0]
        scores.append(score)
        logger.debug(f"   [Deletion] Removed: {feat:<25} | New Score: {score:.4f}")

    return scores

def insertion_curve(model, x, feature_order):
    scores = []
    x_masked = np.zeros_like(x) # Zero baseline for insertion
    
    for feat in feature_order:
        idx = FEATURE_NAMES.index(feat)
        x_masked[0, idx] = x[0, idx]
        score = model.predict(x_masked, verbose=0)[0][0]
        scores.append(score)
        logger.debug(f"   [Insertion] Added:  {feat:<25} | New Score: {score:.4f}")

    return scores

def compute_sensitivity(model, explainer, x, sigma=0.01, runs=10, nsamples=200, random_seed=42):
    """
    Computes explainer robustness to small input perturbations.
    Only numerical features are perturbed to preserve categorical semantic validity.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    base = explainer.shap_values(x, nsamples=nsamples)[0]
    if isinstance(base, (list, np.ndarray)) and len(base.shape) > 0:
        base = base[0] if len(base.shape) > 1 else base

    # Perturb ONLY numerical features to avoid invalid fractional categorical labels
    num_indices = [FEATURE_NAMES.index(c) for c in NUMERICAL_COLS if c in FEATURE_NAMES]

    max_diff = 0.0
    for _ in range(runs):
        x_noisy = x.copy()
        noise = np.random.normal(0, sigma, size=len(num_indices))
        x_noisy[0, num_indices] += noise

        shap_noisy = explainer.shap_values(x_noisy, nsamples=nsamples)[0]
        if len(shap_noisy.shape) > 1:
            shap_noisy = shap_noisy[0]

        diff = float(np.linalg.norm(base - shap_noisy))
        max_diff = max(max_diff, diff)

    return max_diff

def normalize(value, min_val, max_val):
    return np.clip((value - min_val) / (max_val - min_val), 0, 1)

def compute_trust_score(auc_del, sensitivity, weights=None, thresholds=None):
    if weights is None:
        weights = TRUST_WEIGHTS
    if thresholds is None:
        thresholds = TRUST_THRESHOLDS

    faithfulness = 1 - normalize(auc_del, 0, 1)
    robustness = 1 - normalize(sensitivity, 0, 1.0)
    trust = weights.get("faithfulness", 0.5) * faithfulness + weights.get("robustness", 0.5) * robustness
    
    high_thresh = thresholds.get("HIGH", 0.8)
    med_thresh = thresholds.get("MEDIUM", 0.6)
    label = "HIGH TRUST" if trust >= high_thresh else "MEDIUM TRUST" if trust >= med_thresh else "LOW TRUST"
    
    return {
        "trust_score": float(trust),
        "faithfulness_score": float(faithfulness),
        "robustness_score": float(robustness),
        "trust_label": label
    }

def generate_counterfactuals(
    user_input,
    model,
    scaler,
    label_encoders,
    imputer_num,
    imputer_cat,
    threshold=DECISION_THRESHOLD
):
    """
    Actionability: Search for changes to flip High Risk -> Low Risk
    Incorporates caps and keeps dependent loan fields consistent.
    """
    cf_results = []
    step = CF_CONFIG.get("step", 0.1)
    max_income_inc = CF_CONFIG.get("max_income_increase", 0.5)
    max_credit_dec = CF_CONFIG.get("max_credit_decrease", 0.5)
    min_credit_floor = CF_CONFIG.get("min_credit_floor", 1000.0)
    
    # 1. Income Increase Search (capped at max_income_increase, e.g. +50%)
    if "AMT_INCOME_TOTAL" in user_input:
        temp_input = user_input.copy()
        original_income = float(temp_input["AMT_INCOME_TOTAL"])
        num_steps = int(round(max_income_inc / step))
        
        for i in range(1, num_steps + 1): 
            pct = round(step * i, 2)
            new_income = original_income * (1 + pct)
            temp_input["AMT_INCOME_TOTAL"] = new_income
            
            x_cf = preprocess_input(
                temp_input, scaler, label_encoders, imputer_num, imputer_cat
            )
            prob = float(model.predict(x_cf, verbose=0)[0][0])
            
            if prob < threshold:
                cf_results.append(
                    f"Increase Income to {new_income:.0f} (+{int(pct*100)}%) -> New Risk Score: {prob:.2f}"
                )
                break

    # 2. Credit Amount Reduction Search with Dependent Field Scaling (AMT_ANNUITY, AMT_GOODS_PRICE)
    if "AMT_CREDIT" in user_input:
        temp_input = user_input.copy()
        original_credit = float(temp_input["AMT_CREDIT"])
        original_annuity = float(temp_input.get("AMT_ANNUITY", 0.0))
        original_goods = float(temp_input.get("AMT_GOODS_PRICE", 0.0))
        num_steps = int(round(max_credit_dec / step))
        
        for i in range(1, num_steps + 1):
            pct = round(step * i, 2)
            factor = 1.0 - pct
            new_credit = max(original_credit * factor, min_credit_floor)
            temp_input["AMT_CREDIT"] = new_credit
            
            # Co-scale dependent fields proportionally
            if original_annuity > 0:
                temp_input["AMT_ANNUITY"] = max(original_annuity * factor, 0.0)
            if original_goods > 0:
                temp_input["AMT_GOODS_PRICE"] = max(original_goods * factor, 0.0)
             
            x_cf = preprocess_input(
                temp_input, scaler, label_encoders, imputer_num, imputer_cat
            )
            prob = float(model.predict(x_cf, verbose=0)[0][0])
            
            if prob < threshold:
                cf_results.append(
                    f"Reduce Loan Amount to {new_credit:.0f} (-{int(pct*100)}%) -> New Risk Score: {prob:.2f}"
                )
                break
                
    if not cf_results:
        return ["No simple changes found to reverse the decision."]
    
    return cf_results



