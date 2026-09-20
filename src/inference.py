import numpy as np
import pandas as pd
from .preprocessing import preprocess_input, FEATURE_NAMES
from .xai_engine import (
    deletion_curve, insertion_curve, compute_sensitivity,
    compute_trust_score, generate_counterfactuals,
    compute_robustness_v2
)
from .report import generate_text_explanation, generate_audit_report
from .config import DECISION_THRESHOLD, METRIC_VERSION, logger

def infer_loan_decision(
    user_input, 
    model, 
    scaler, 
    label_encoders, 
    explainer, 
    imputer_num,
    imputer_cat,
    background_mean,
    threshold=DECISION_THRESHOLD
):
    
    # 1. Preprocess
    x = preprocess_input(
        user_input, scaler, label_encoders, imputer_num, imputer_cat
    )

    # 2. Predict
    prob = float(model.predict(x, verbose=0)[0][0])
    decision = "High Risk" if prob >= threshold else "Low Risk" # Target 1 is Defaulter
    
    # 3. Explain
    shap_vals = explainer.shap_values(x, nsamples=200)[0]
    if len(shap_vals.shape) > 1: shap_vals = shap_vals[0] # Handle shape
    
    explanation_df = pd.DataFrame({"feature": FEATURE_NAMES, "shap_value": shap_vals})
    explanation_df["abs"] = explanation_df["shap_value"].abs()
    explanation_df = explanation_df.sort_values("abs", ascending=False)
    
    # 4. AUC Metrics
    ranked = explanation_df["feature"].tolist()
    initial_score = prob
    
    # Deletion Curve (SHAP-ordered)
    del_scores = deletion_curve(model, x.copy(), ranked, background_mean)
    del_scores = [initial_score] + del_scores
    auc_del = np.trapz(del_scores, np.linspace(0, 1, len(del_scores)))
    
    # Insertion Curve (Baseline=Zeros)
    x_masked = np.zeros_like(x)
    baseline_score = model.predict(x_masked, verbose=0)[0][0]
    
    ins_scores = insertion_curve(model, x.copy(), ranked)
    ins_scores = [baseline_score] + ins_scores
    auc_ins = np.trapz(ins_scores, np.linspace(0, 1, len(ins_scores)))
    
    # Random Baseline Deletion (for v2 faithfulness and comparison)
    random_features = FEATURE_NAMES.copy()
    np.random.shuffle(random_features)
    
    del_rand = deletion_curve(model, x.copy(), random_features, background_mean)
    del_rand = [initial_score] + del_rand
    auc_del_random = np.trapz(del_rand, np.linspace(0, 1, len(del_rand)))
    
    # 5. Robustness & Trust (v1/v2 branching)
    if METRIC_VERSION == "v2":
        rob_result = compute_robustness_v2(model, explainer, x, nsamples=200)
        sensitivity = rob_result["raw_min_corr"]  # for reporting
        trust = compute_trust_score(
            auc_del, auc_random=auc_del_random,
            robustness_v2=rob_result["robustness"]
        )
    else:
        sensitivity = compute_sensitivity(model, explainer, x, nsamples=200)
        trust = compute_trust_score(auc_del, sensitivity=sensitivity)
    
    logger.debug(f"AUC-Del: {auc_del:.4f} (Rand: {auc_del_random:.4f}) | AUC-Ins: {auc_ins:.4f}")
    
    # 6. Counterfactuals (only if High Risk)
    counterfactuals = None
    if decision == "High Risk":
        logger.debug("Generating Counterfactuals...")
        counterfactuals = generate_counterfactuals(
            user_input, model, scaler, label_encoders,
            imputer_num, imputer_cat, threshold=threshold
        )
        logger.debug(f"Counterfactuals Found: {counterfactuals}")

    report = generate_audit_report(
        decision, prob, explanation_df, 
        generate_text_explanation(explanation_df), 
        auc_del, sensitivity, 
        trust,
        counterfactuals=counterfactuals,
        auc_insertion=round(auc_ins, 4),
        auc_del_random=round(auc_del_random, 4)
    )
    
    return report



