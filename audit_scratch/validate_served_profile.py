"""
audit_scratch/validate_served_profile.py
Runs the exact served profile over:
1. The 100-applicant faithfulness cohort (nsamples=200, seed=42)
2. The 30-applicant robustness cohort (runs=3, sigma=0.10, nsamples=100, seed=42)

Compares directly with the offline audit profile (nsamples=1000, runs=10).
"""
import os
import sys
import json
import time
import itertools
import numpy as np
import scipy.stats as st
import tensorflow as tf
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data, get_target_and_features, transform_data,
    load_preprocessors, FEATURE_NAMES, NUMERICAL_COLS
)
from src.xai_engine import _safe_shap_values, _shap_ranking, compute_robustness_v3
from src.config import SCORE_THRESHOLD, SHAP_CONFIG

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

COMBOS_K3 = list(itertools.combinations(range(len(FEATURE_NAMES)), 3))
COMBO_MAP_K3 = {tuple(sorted(c)): idx for idx, c in enumerate(COMBOS_K3)}

def evaluate_exhaustive_k3_drops(model, x, p0, background_mean, threshold=SCORE_THRESHOLD):
    sign = 1.0 if p0 >= threshold else -1.0
    m = len(COMBOS_K3)
    X_batch = np.repeat(x, m, axis=0)
    for i, subset in enumerate(COMBOS_K3):
        X_batch[i, list(subset)] = background_mean[list(subset)]
    p_masked = model(X_batch, training=False).numpy().reshape(-1)
    all_drops = sign * (p0 - p_masked)
    return all_drops, sign

def main():
    print("=" * 70)
    print("SERVED PROFILE VALIDATION ACROSS 100 FAITHFULNESS & 30 ROBUSTNESS APPLICANTS")
    print("Served config: SHAP nsamples=200, Robustness runs=3 @ sigma=0.10 (nsamples=100)")
    print("=" * 70)

    # 1. Load preprocessors & retrained model
    model = tf.keras.models.load_model(os.path.join(PROJECT_ROOT, "models", "black_box_loan_model.keras"))
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(os.path.join(PROJECT_ROOT, "models"))

    # 2. Split dataset cleanly to obtain X_train and X_test
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)

    X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=123, stratify=y_train_full
    )

    X_train = transform_data(X_train_raw, imputer_num, imputer_cat, label_encoders, scaler)
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)

    X_train_np = X_train.values.astype(np.float32)
    X_test_np = X_test.values.astype(np.float32)
    background_mean = np.mean(X_train_np, axis=0).astype(np.float32)

    import shap
    background = shap.sample(X_train_np, 100, random_state=42)
    def model_predict(x):
        return model(x, training=False).numpy().reshape(-1)
    explainer = shap.KernelExplainer(model_predict, background)

    # 3. Load the 100 audit cohort applicants & audit SHAP cache
    meta_path = os.path.join(PROJECT_ROOT, "artifacts", "shap_cache_100_meta.json")
    cache_path = os.path.join(PROJECT_ROOT, "artifacts", "shap_cache_100.npy")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    audit_shap = np.load(cache_path)
    cohort_100 = meta_data["cohort"]

    print(f"\nEvaluating Served SHAP (nsamples=200, seed=42) on 100 cohort applicants...")
    t0 = time.time()
    served_shap_vectors = []
    served_k3_percentiles = []
    served_drops = []
    audit_drops = []
    spearman_rank_correlations = []

    for i, item in enumerate(cohort_100):
        test_idx = item["test_idx"]
        x = X_test_np[[test_idx]]
        p0 = float(model_predict(x)[0])

        # Exact served config: seed=42, nsamples=200
        np.random.seed(42)
        s_shap = _safe_shap_values(explainer, x, nsamples=200)
        served_shap_vectors.append(s_shap)

        # Audit SHAP from cache
        a_shap = audit_shap[i]

        # Ranking correlation between served and audit SHAP
        s_rank = np.argsort(-np.abs(s_shap))
        a_rank = np.argsort(-np.abs(a_shap))
        sp_corr = float(spearmanr(s_rank, a_rank).statistic)
        spearman_rank_correlations.append(sp_corr)

        # Combinatorial evaluation for k=3
        all_drops, _ = evaluate_exhaustive_k3_drops(model, x, p0, background_mean, threshold=SCORE_THRESHOLD)
        
        s_top3 = tuple(sorted(s_rank[:3]))
        drop_s = float(all_drops[COMBO_MAP_K3[s_top3]])
        served_drops.append(drop_s)

        a_top3 = tuple(sorted(a_rank[:3]))
        drop_a = float(all_drops[COMBO_MAP_K3[a_top3]])
        audit_drops.append(drop_a)

        pct_s = float(np.sum(all_drops <= drop_s) / len(all_drops))
        served_k3_percentiles.append(pct_s)

        if (i + 1) % 25 == 0 or (i + 1) == 100:
            print(f"  Processed [{i+1:03d}/100] ({time.time() - t0:.1f}s)...", flush=True)

    served_k3_percentiles = np.array(served_k3_percentiles)
    pass_rate_k3_served = float(np.mean(served_k3_percentiles >= 0.95))
    mean_faith_pct_served = float(np.mean(served_k3_percentiles))
    median_faith_pct_served = float(np.median(served_k3_percentiles))
    mean_rank_corr = float(np.mean(spearman_rank_correlations))

    # 4. Evaluate Served Robustness on the 30 robustness applicants
    raw_arrays_path = os.path.join(PROJECT_ROOT, "reports", "robustness_raw_arrays.json")
    with open(raw_arrays_path, "r", encoding="utf-8") as f:
        rob_meta = json.load(f)
    rob_indices = rob_meta["metadata"]["test_applicant_indices"]

    print(f"\nEvaluating Served Robustness (sigma=0.10, runs=3, nsamples=100) on 30 applicants...")
    t1 = time.time()
    served_rob_overlaps = []
    served_rob_spearmans = []
    served_rob_scores = []

    for j, idx in enumerate(rob_indices):
        x = X_test_np[[idx]]
        res = compute_robustness_v3(
            model, explainer, x, sigma=0.10, runs=3, nsamples=100, random_seed=42
        )
        served_rob_overlaps.append(res["mean_overlap"])
        served_rob_spearmans.append(res["mean_spearman"])
        served_rob_scores.append(res["robustness"])

        if (j + 1) % 10 == 0 or (j + 1) == 30:
            print(f"  Processed [{j+1:02d}/30] ({time.time() - t1:.1f}s)...", flush=True)

    mean_rob_overlap_served = float(np.mean(served_rob_overlaps))
    median_rob_overlap_served = float(np.median(served_rob_overlaps))
    mean_rob_spearman_served = float(np.mean(served_rob_spearmans))
    median_rob_spearman_served = float(np.median(served_rob_spearmans))
    mean_rob_score_served = float(np.mean(served_rob_scores))

    # 5. Summary comparison
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON: SERVED PROFILE VS. AUDIT PROFILE")
    print("=" * 70)
    print(f"1. Faithfulness k=3 Percentile >= 0.95 Pass Rate:")
    print(f"   - Audit Profile (nsamples=1000) : 38.0%")
    print(f"   - Served Profile (nsamples=200) : {pass_rate_k3_served * 100:.1f}%")
    print(f"\n2. Mean Faithfulness Percentile:")
    print(f"   - Audit Profile (nsamples=1000) : 0.7784")
    print(f"   - Served Profile (nsamples=200) : {mean_faith_pct_served:.4f} (Median: {median_faith_pct_served:.4f})")
    print(f"\n3. Robustness at sigma=0.10:")
    print(f"   - Mean Top-3 Overlap : Audit = 0.9289 | Served = {mean_rob_overlap_served:.4f} (Median: {median_rob_overlap_served:.4f})")
    print(f"   - Mean Spearman      : Audit = 0.5645 | Served = {mean_rob_spearman_served:.4f} (Median: {median_rob_spearman_served:.4f})")
    print(f"   - Mean Robustness v3 : Audit = 0.7467 | Served = {mean_rob_score_served:.4f}")
    print(f"\n4. Correlation Between Served & Audit SHAP Rankings:")
    print(f"   - Mean Spearman Rank Correlation: {mean_rank_corr:.4f}")
    print("=" * 70)

    # Save to json report
    out_path = os.path.join(PROJECT_ROOT, "reports", "served_profile_validation.json")
    results_dict = {
        "metadata": {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "served_profile": {
                "shap_nsamples": 200,
                "robustness_runs": 3,
                "robustness_nsamples": 100,
                "robustness_sigma": 0.10,
                "random_seed": 42
            },
            "audit_profile": {
                "shap_nsamples": 1000,
                "robustness_runs": 10,
                "robustness_nsamples": 1000,
                "robustness_sigma": 0.10,
                "random_seed": 42
            }
        },
        "faithfulness_comparison": {
            "pass_rate_k3_ge_095": {
                "audit": 0.380,
                "served": round(pass_rate_k3_served, 4)
            },
            "mean_faithfulness_percentile": {
                "audit": 0.7784,
                "served": round(mean_faith_pct_served, 4)
            },
            "median_faithfulness_percentile": {
                "audit": 0.8360,
                "served": round(median_faith_pct_served, 4)
            }
        },
        "robustness_comparison_sigma_010": {
            "mean_top3_overlap": {
                "audit": 0.9289,
                "served": round(mean_rob_overlap_served, 4)
            },
            "median_top3_overlap": {
                "audit": 0.9667,
                "served": round(median_rob_overlap_served, 4)
            },
            "mean_spearman": {
                "audit": 0.5645,
                "served": round(mean_rob_spearman_served, 4)
            },
            "median_spearman": {
                "audit": 0.5827,
                "served": round(median_rob_spearman_served, 4)
            },
            "mean_robustness_score": {
                "audit": 0.7467,
                "served": round(mean_rob_score_served, 4)
            }
        },
        "served_vs_audit_shap_correlation": {
            "mean_spearman": round(mean_rank_corr, 4)
        }
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
    print(f"\nSaved results to {out_path}")

if __name__ == "__main__":
    main()
