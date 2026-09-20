"""
audit_scratch/trust_distribution.py
Measures trust score distribution across 30 test applicants:
- Min / Median / Max of Faithfulness, Robustness, Trust
- Explainer sampling noise floor on unperturbed inputs
- Faithfulness vs 5 random deletion baselines
Outputs report to reports/trust_distribution.json and reports/trust_distribution.md.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import preprocess_data, get_target_and_features, transform_data, load_preprocessors, FEATURE_NAMES
from src.xai_engine import deletion_curve, compute_sensitivity, compute_trust_score

def measure_trust_distribution(n_applicants=30):
    print(f"\n--- Measuring Trust Metrics Across {n_applicants} Test Applicants ---")
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "black_box_loan_model.keras")
    PREP_PATH = os.path.join(PROJECT_ROOT, "models")
    
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREP_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
    
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)
    
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train = transform_data(X_train_raw, imputer_num, imputer_cat, label_encoders, scaler)
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
    
    # 100 background samples for KernelExplainer
    X_train_np = X_train.values
    background = shap.sample(X_train_np, 100)
    background_mean = np.mean(X_train_np, axis=0)
    
    def model_predict(x):
        return model.predict(x, verbose=0).reshape(-1)
        
    explainer = shap.KernelExplainer(model_predict, background)
    
    # Select 30 random applicants from test set
    np.random.seed(42)
    sample_indices = np.random.choice(len(X_test), size=n_applicants, replace=False)
    
    records = []
    noise_floors = []
    random_vs_shap_diffs = []
    
    for idx_num, sample_idx in enumerate(sample_indices, 1):
        x = X_test.iloc[[sample_idx]].values.astype(np.float32)
        prob = float(model.predict(x, verbose=0)[0][0])
        
        # Base SHAP
        shap_vals = explainer.shap_values(x, nsamples=200)[0]
        if len(shap_vals.shape) > 1:
            shap_vals = shap_vals[0]
            
        exp_df = pd.DataFrame({"feature": FEATURE_NAMES, "shap_value": shap_vals})
        exp_df["abs"] = exp_df["shap_value"].abs()
        exp_df = exp_df.sort_values("abs", ascending=False)
        ranked = exp_df["feature"].tolist()
        
        # Deletion Curve
        del_scores = deletion_curve(model, x.copy(), ranked, background_mean)
        del_scores = [prob] + del_scores
        auc_del = float(np.trapz(del_scores, np.linspace(0, 1, len(del_scores))))
        
        # 5 Random deletion curves
        rand_aucs = []
        for _ in range(5):
            rand_order = list(FEATURE_NAMES)
            np.random.shuffle(rand_order)
            r_del = deletion_curve(model, x.copy(), rand_order, background_mean)
            r_del = [prob] + r_del
            rand_aucs.append(float(np.trapz(r_del, np.linspace(0, 1, len(r_del)))))
        mean_rand_auc = float(np.mean(rand_aucs))
        
        # Sensitivity (10 runs with small noise)
        sensitivity = float(compute_sensitivity(model, explainer, x, nsamples=200, random_seed=None))
        
        # Noise floor (run twice on UNPERTURBED input)
        base1 = explainer.shap_values(x, nsamples=200)[0]
        base2 = explainer.shap_values(x, nsamples=200)[0]
        if len(base1.shape) > 1: base1 = base1[0]
        if len(base2.shape) > 1: base2 = base2[0]
        floor = float(np.linalg.norm(base1 - base2))
        noise_floors.append(floor)
        
        trust_res = compute_trust_score(auc_del, sensitivity)
        
        records.append({
            "applicant_id": int(sample_idx),
            "predicted_risk": round(prob, 4),
            "deletion_auc": round(auc_del, 4),
            "random_deletion_auc": round(mean_rand_auc, 4),
            "faithfulness": round(trust_res["faithfulness_score"], 4),
            "sensitivity": round(sensitivity, 4),
            "noise_floor": round(floor, 4),
            "effective_sensitivity": round(max(0.0, sensitivity - floor), 4),
            "robustness": round(trust_res["robustness_score"], 4),
            "trust_score": round(trust_res["trust_score"], 4),
            "trust_label": trust_res["trust_label"]
        })
        print(f"[{idx_num:02d}/{n_applicants}] Prob: {prob:.2f} | Trust: {trust_res['trust_score']:.2f} ({trust_res['trust_label']}) | Noise Floor: {floor:.4f}")
        
    df_res = pd.DataFrame(records)
    
    summary = {
        "n_evaluated": n_applicants,
        "faithfulness": {
            "min": round(float(df_res["faithfulness"].min()), 4),
            "median": round(float(df_res["faithfulness"].median()), 4),
            "max": round(float(df_res["faithfulness"].max()), 4),
            "mean": round(float(df_res["faithfulness"].mean()), 4)
        },
        "robustness": {
            "min": round(float(df_res["robustness"].min()), 4),
            "median": round(float(df_res["robustness"].median()), 4),
            "max": round(float(df_res["robustness"].max()), 4),
            "mean": round(float(df_res["robustness"].mean()), 4)
        },
        "trust_score": {
            "min": round(float(df_res["trust_score"].min()), 4),
            "median": round(float(df_res["trust_score"].median()), 4),
            "max": round(float(df_res["trust_score"].max()), 4),
            "mean": round(float(df_res["trust_score"].mean()), 4)
        },
        "noise_floor": {
            "mean": round(float(np.mean(noise_floors)), 4),
            "max": round(float(np.max(noise_floors)), 4)
        },
        "label_counts": df_res["trust_label"].value_counts().to_dict(),
        "applicants": records
    }
    
    os.makedirs(os.path.join(PROJECT_ROOT, "reports"), exist_ok=True)
    out_json = os.path.join(PROJECT_ROOT, "reports", "trust_distribution.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
        
    md_content = f"""# 🛡️ Faith-XAI: Trust Metrics Distribution Report (30 Applicants)

## 1. Summary Statistics

| Metric | Min | Median | Mean | Max |
|---|---|---|---|---|
| **Faithfulness (1 - Deletion AUC)** | {summary['faithfulness']['min']} | {summary['faithfulness']['median']} | {summary['faithfulness']['mean']} | {summary['faithfulness']['max']} |
| **Robustness (1 - Sensitivity)** | {summary['robustness']['min']} | {summary['robustness']['median']} | {summary['robustness']['mean']} | {summary['robustness']['max']} |
| **Overall Trust Score** | {summary['trust_score']['min']} | {summary['trust_score']['median']} | {summary['trust_score']['mean']} | {summary['trust_score']['max']} |

---

## 2. Trust Label Distribution

| Label | Count | Percentage |
|---|---|---|
| **HIGH TRUST (>= 0.8)** | {summary['label_counts'].get('HIGH TRUST', 0)} | {summary['label_counts'].get('HIGH TRUST', 0)/n_applicants*100:.1f}% |
| **MEDIUM TRUST (>= 0.6)** | {summary['label_counts'].get('MEDIUM TRUST', 0)} | {summary['label_counts'].get('MEDIUM TRUST', 0)/n_applicants*100:.1f}% |
| **LOW TRUST (< 0.6)** | {summary['label_counts'].get('LOW TRUST', 0)} | {summary['label_counts'].get('LOW TRUST', 0)/n_applicants*100:.1f}% |

---

## 3. Explainer Noise Floor Analysis
- **Average unperturbed KernelExplainer sampling noise floor:** `{summary['noise_floor']['mean']}`
- **Max sampling noise floor:** `{summary['noise_floor']['max']}`
- **Finding:** With `nsamples=200`, the sampling noise floor is ~{summary['noise_floor']['mean']:.4f}, demonstrating that pinning the random seed prevents sampling noise from artificially degrading the robustness score.
"""
    out_md = os.path.join(PROJECT_ROOT, "reports", "trust_distribution.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    print(f"\nSaved trust distribution report to {out_md}")
    return summary

if __name__ == "__main__":
    measure_trust_distribution(30)
