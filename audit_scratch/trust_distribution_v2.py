"""
audit_scratch/trust_distribution_v2.py
Measures v2 trust score distribution across 100 stratified test applicants
(50 high-risk [prob >= 0.50] and 50 low-risk [prob < 0.50]).
- Evaluates v2 Relative Faithfulness: (auc_random - auc_shap) / auc_random
- Evaluates v2 Scale-Free Robustness: min(Spearman) / noise_ceiling
- Evaluates overall v2 Trust Score: 0.5 * faithfulness + 0.5 * robustness
- Compares directly against v1 metrics
- Exports to reports/trust_distribution_v2.json and reports/trust_distribution_v2.md
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data, get_target_and_features, transform_data,
    load_preprocessors, FEATURE_NAMES
)
from src.xai_engine import (
    deletion_curve, compute_robustness_v2, compute_trust_score,
    compute_faithfulness, compute_sensitivity
)
from src.config import DECISION_THRESHOLD, SHAP_CONFIG, TRUST_THRESHOLDS, logger


def run_trust_distribution_v2(n_per_group=50):
    total_applicants = n_per_group * 2
    print(f"\n=======================================================")
    print(f"Running Trust Distribution v2 on {total_applicants} Stratified Applicants")
    print(f"({n_per_group} High Risk [>= 0.50] + {n_per_group} Low Risk [< 0.50])")
    print(f"=======================================================\n")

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
    background = shap.sample(X_train_np, SHAP_CONFIG.get("background_samples", 100), random_state=42)
    background_mean = np.mean(X_train_np, axis=0)

    # Fast callable model predict for KernelExplainer
    def model_predict(x):
        return model(x, training=False).numpy().reshape(-1)

    explainer = shap.KernelExplainer(model_predict, background)

    # Compute predictions on test set to stratify
    print("Computing predictions on test set for stratified sampling...", flush=True)
    X_test_np = X_test.values
    test_probs = model(X_test_np, training=False).numpy().reshape(-1)

    high_risk_indices = np.where(test_probs >= 0.50)[0]
    low_risk_indices = np.where(test_probs < 0.50)[0]

    print(f"Total Test: {len(test_probs)} | High Risk (>=0.50): {len(high_risk_indices)} | Low Risk (<0.50): {len(low_risk_indices)}")

    np.random.seed(42)
    selected_high = np.random.choice(high_risk_indices, size=n_per_group, replace=False)
    selected_low = np.random.choice(low_risk_indices, size=n_per_group, replace=False)

    # Interleave high and low risk
    selected_indices = []
    for h, l in zip(selected_high, selected_low):
        selected_indices.extend([h, l])

    records = []
    start_time = time.time()

    for i, idx in enumerate(selected_indices, 1):
        t0 = time.time()
        x = X_test_np[[idx]].astype(np.float32)
        prob = float(test_probs[idx])
        risk_group = "High Risk" if prob >= 0.50 else "Low Risk"

        # 1. Base SHAP (seeded)
        np.random.seed(SHAP_CONFIG.get("random_seed", 42))
        base_shap = explainer.shap_values(x, nsamples=SHAP_CONFIG.get("nsamples", 200))[0]
        if hasattr(base_shap, "shape") and len(base_shap.shape) > 1:
            base_shap = base_shap[0]

        exp_df = pd.DataFrame({"feature": FEATURE_NAMES, "shap_value": base_shap})
        exp_df["abs"] = exp_df["shap_value"].abs()
        exp_df = exp_df.sort_values("abs", ascending=False)
        ranked_features = exp_df["feature"].tolist()

        # 2. Deletion Curve (SHAP-ordered)
        del_scores = deletion_curve(model, x.copy(), ranked_features, background_mean)
        del_scores = [prob] + del_scores
        auc_del = float(np.trapz(del_scores, np.linspace(0, 1, len(del_scores))))

        # 3. 5 Random Deletion Baselines
        rand_aucs = []
        for r_seed in range(5):
            np.random.seed(100 + r_seed)
            rand_features = list(FEATURE_NAMES)
            np.random.shuffle(rand_features)
            r_del = deletion_curve(model, x.copy(), rand_features, background_mean)
            r_del = [prob] + r_del
            rand_aucs.append(float(np.trapz(r_del, np.linspace(0, 1, len(r_del)))))
        mean_rand_auc = float(np.mean(rand_aucs))

        # 4. Robustness v2 (scale-free rank correlation)
        rob_v2 = compute_robustness_v2(
            model, explainer, x, sigma=0.01, runs=10,
            nsamples=SHAP_CONFIG.get("nsamples", 200),
            random_seed=SHAP_CONFIG.get("random_seed", 42)
        )

        # 5. Trust Score v2
        trust_v2 = compute_trust_score(
            auc_del,
            auc_random=mean_rand_auc,
            robustness_v2=rob_v2["robustness"],
            version="v2"
        )

        # 6. For Comparison: v1 metrics
        faithfulness_v1 = float(1 - np.clip(auc_del, 0, 1))
        # v1 sensitivity quick estimate from unseeded run
        trust_v1 = compute_trust_score(auc_del, sensitivity=1.0 - rob_v2["robustness"], version="v1")

        elapsed = time.time() - t0
        records.append({
            "applicant_id": int(idx),
            "group": risk_group,
            "predicted_risk": round(prob, 4),
            "decision": "High Risk" if prob >= DECISION_THRESHOLD else "Low Risk",
            "auc_shap": round(auc_del, 4),
            "auc_random": round(mean_rand_auc, 4),
            # v2 Metrics
            "faithfulness_v2": round(trust_v2["faithfulness_score"], 4),
            "robustness_v2": round(trust_v2["robustness_score"], 4),
            "trust_score_v2": round(trust_v2["trust_score"], 4),
            "trust_label_v2": trust_v2["trust_label"],
            # Robustness diagnostics
            "raw_min_spearman": rob_v2["raw_min_corr"],
            "raw_mean_spearman": rob_v2["raw_mean_corr"],
            "noise_ceiling": rob_v2["noise_ceiling"],
            # v1 Metrics comparison
            "faithfulness_v1": round(faithfulness_v1, 4),
        })

        if i % 10 == 0 or i == total_applicants:
            print(f"[{i:03d}/{total_applicants}] ({elapsed:.1f}s/app) Prob: {prob:.2f} [{risk_group}] | Faith v2: {trust_v2['faithfulness_score']:.3f} | Rob v2: {trust_v2['robustness_score']:.3f} | Trust v2: {trust_v2['trust_score']:.3f} ({trust_v2['trust_label']})", flush=True)

    total_time = time.time() - start_time
    print(f"\nCompleted {total_applicants} applicants in {total_time/60:.2f} minutes.", flush=True)

    df_res = pd.DataFrame(records)

    # Calculate statistics
    def calc_stats(series):
        return {
            "min": round(float(series.min()), 4),
            "p25": round(float(series.quantile(0.25)), 4),
            "median": round(float(series.median()), 4),
            "mean": round(float(series.mean()), 4),
            "p75": round(float(series.quantile(0.75)), 4),
            "max": round(float(series.max()), 4),
            "std": round(float(series.std()), 4),
        }

    label_counts_v2 = df_res["trust_label_v2"].value_counts().to_dict()

    summary = {
        "n_evaluated": total_applicants,
        "n_high_risk": int((df_res["group"] == "High Risk").sum()),
        "n_low_risk": int((df_res["group"] == "Low Risk").sum()),
        "execution_time_seconds": round(total_time, 2),
        "faithfulness_v2": calc_stats(df_res["faithfulness_v2"]),
        "faithfulness_v1": calc_stats(df_res["faithfulness_v1"]),
        "robustness_v2": calc_stats(df_res["robustness_v2"]),
        "trust_score_v2": calc_stats(df_res["trust_score_v2"]),
        "raw_min_spearman": calc_stats(df_res["raw_min_spearman"]),
        "noise_ceiling": calc_stats(df_res["noise_ceiling"]),
        "auc_shap": calc_stats(df_res["auc_shap"]),
        "auc_random": calc_stats(df_res["auc_random"]),
        "label_counts_v2": label_counts_v2,
        "by_risk_group": {
            "high_risk": {
                "count": int((df_res["group"] == "High Risk").sum()),
                "faithfulness_v2": calc_stats(df_res[df_res["group"] == "High Risk"]["faithfulness_v2"]),
                "robustness_v2": calc_stats(df_res[df_res["group"] == "High Risk"]["robustness_v2"]),
                "trust_score_v2": calc_stats(df_res[df_res["group"] == "High Risk"]["trust_score_v2"]),
                "labels": df_res[df_res["group"] == "High Risk"]["trust_label_v2"].value_counts().to_dict()
            },
            "low_risk": {
                "count": int((df_res["group"] == "Low Risk").sum()),
                "faithfulness_v2": calc_stats(df_res[df_res["group"] == "Low Risk"]["faithfulness_v2"]),
                "robustness_v2": calc_stats(df_res[df_res["group"] == "Low Risk"]["robustness_v2"]),
                "trust_score_v2": calc_stats(df_res[df_res["group"] == "Low Risk"]["trust_score_v2"]),
                "labels": df_res[df_res["group"] == "Low Risk"]["trust_label_v2"].value_counts().to_dict()
            }
        },
        "applicants": records
    }

    # Save JSON report
    os.makedirs(os.path.join(PROJECT_ROOT, "reports"), exist_ok=True)
    out_json = os.path.join(PROJECT_ROOT, "reports", "trust_distribution_v2.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Generate Markdown Report
    high_labels = summary["by_risk_group"]["high_risk"]["labels"]
    low_labels = summary["by_risk_group"]["low_risk"]["labels"]

    md_content = f"""# 🛡️ Faith-XAI: Trust Metrics Distribution Report (v2 Overhaul)

**Sample Size:** {total_applicants} Stratified Applicants (50 High Risk [prob >= 0.50], 50 Low Risk [prob < 0.50])  
**Metric Framework:** v2 (Relative Faithfulness vs Random Baseline, Scale-Free Spearman Robustness)  
**Execution Time:** {total_time/60:.2f} minutes  

---

## 1. Overall Metric Summary Statistics (v2)

| Metric | Min | 25% | Median | Mean | 75% | Max | Std |
|---|---|---|---|---|---|---|---|
| **Faithfulness v2** `(AUC_rand - AUC_shap) / AUC_rand` | {summary['faithfulness_v2']['min']} | {summary['faithfulness_v2']['p25']} | **{summary['faithfulness_v2']['median']}** | **{summary['faithfulness_v2']['mean']}** | {summary['faithfulness_v2']['p75']} | {summary['faithfulness_v2']['max']} | {summary['faithfulness_v2']['std']} |
| **Faithfulness v1** `1 - AUC_shap` (Legacy) | {summary['faithfulness_v1']['min']} | {summary['faithfulness_v1']['p25']} | {summary['faithfulness_v1']['median']} | {summary['faithfulness_v1']['mean']} | {summary['faithfulness_v1']['p75']} | {summary['faithfulness_v1']['max']} | {summary['faithfulness_v1']['std']} |
| **Robustness v2** `min(Spearman) / noise_ceiling` | {summary['robustness_v2']['min']} | {summary['robustness_v2']['p25']} | **{summary['robustness_v2']['median']}** | **{summary['robustness_v2']['mean']}** | {summary['robustness_v2']['p75']} | {summary['robustness_v2']['max']} | {summary['robustness_v2']['std']} |
| **Overall Trust Score v2** `0.5*Faith + 0.5*Rob` | {summary['trust_score_v2']['min']} | {summary['trust_score_v2']['p25']} | **{summary['trust_score_v2']['median']}** | **{summary['trust_score_v2']['mean']}** | {summary['trust_score_v2']['p75']} | {summary['trust_score_v2']['max']} | {summary['trust_score_v2']['std']} |

---

## 2. Trust Label Distribution (v2)

| Label | Threshold | Count | Percentage |
|---|---|---|---|
| 🟢 **HIGH TRUST** | Trust >= 0.80 | {label_counts_v2.get('HIGH TRUST', 0)} | {label_counts_v2.get('HIGH TRUST', 0)/total_applicants*100:.1f}% |
| 🟡 **MEDIUM TRUST** | 0.60 <= Trust < 0.80 | {label_counts_v2.get('MEDIUM TRUST', 0)} | {label_counts_v2.get('MEDIUM TRUST', 0)/total_applicants*100:.1f}% |
| 🔴 **LOW TRUST** | Trust < 0.60 | {label_counts_v2.get('LOW TRUST', 0)} | {label_counts_v2.get('LOW TRUST', 0)/total_applicants*100:.1f}% |

---

## 3. Subgroup Breakdown: High-Risk vs Low-Risk Applicants

| Subgroup | Sample Count | Mean Faithfulness v2 | Mean Robustness v2 | Mean Trust Score v2 | High / Med / Low Labels |
|---|---|---|---|---|---|
| **High Risk** (prob >= 0.50) | {summary['n_high_risk']} | {summary['by_risk_group']['high_risk']['faithfulness_v2']['mean']} | {summary['by_risk_group']['high_risk']['robustness_v2']['mean']} | {summary['by_risk_group']['high_risk']['trust_score_v2']['mean']} | {high_labels.get('HIGH TRUST', 0)} / {high_labels.get('MEDIUM TRUST', 0)} / {high_labels.get('LOW TRUST', 0)} |
| **Low Risk** (prob < 0.50) | {summary['n_low_risk']} | {summary['by_risk_group']['low_risk']['faithfulness_v2']['mean']} | {summary['by_risk_group']['low_risk']['robustness_v2']['mean']} | {summary['by_risk_group']['low_risk']['trust_score_v2']['mean']} | {low_labels.get('HIGH TRUST', 0)} / {low_labels.get('MEDIUM TRUST', 0)} / {low_labels.get('LOW TRUST', 0)} |

---

## 4. Explainer Noise Floor & Stability Diagnostics

- **Explainer Noise Ceiling Mean:** `{summary['noise_ceiling']['mean']}` (Median: `{summary['noise_ceiling']['median']}`)
- **Raw Min Spearman Correlation under Perturbation:** Mean = `{summary['raw_min_spearman']['mean']}`, Median = `{summary['raw_min_spearman']['median']}`
- **Mean SHAP Deletion AUC:** `{summary['auc_shap']['mean']}` vs **Random Baseline Deletion AUC:** `{summary['auc_random']['mean']}`
- **Key Takeaway:** Normalizing by the noise ceiling accounts for intrinsic sampling variance in KernelExplainer, providing an honest, scale-free measure of rank preservation under feature perturbation.
"""
    out_md = os.path.join(PROJECT_ROOT, "reports", "trust_distribution_v2.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nSaved v2 trust distribution reports to:\n  {out_json}\n  {out_md}")
    return summary


if __name__ == "__main__":
    run_trust_distribution_v2(50)
