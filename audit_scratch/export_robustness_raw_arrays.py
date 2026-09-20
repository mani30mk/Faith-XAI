"""
audit_scratch/export_robustness_raw_arrays.py
Extracts and dumps raw per-applicant robustness arrays across all perturbation scales,
computes high-precision mean and median Spearman/Overlap, documents perturbed vs unperturbed
columns, and records chance baselines.
"""

import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
v3_path = os.path.join(PROJECT_ROOT, "reports", "validity_checks_v3.json")

with open(v3_path, "r", encoding="utf-8") as f:
    data = json.load(f)

rob_records = data["robustness_v3"]["records"]
n = len(rob_records)
test_indices = [r["test_idx"] for r in rob_records]
raw_scores = [r["raw_score"] for r in rob_records]
risk_groups = [r["risk_group"] for r in rob_records]

from src.preprocessing import NUMERICAL_COLS, CATEGORICAL_COLS

sigmas = ["sigma_0.0", "sigma_0.01", "sigma_0.05", "sigma_0.1", "sigma_0.2"]
out_dict = {
    "metadata": {
        "n_applicants": n,
        "n_runs_per_applicant": 10,
        "nsamples": 1000,
        "seed_explainer": 42,
        "test_applicant_indices": test_indices,
        "applicant_raw_scores": raw_scores,
        "applicant_risk_groups": risk_groups,
    },
    "column_perturbation_specification": {
        "description": "Noise is applied exclusively to continuous numerical features. Categorical features remain strictly unperturbed.",
        "perturbed_columns_count": len(NUMERICAL_COLS),
        "perturbed_numerical_columns": NUMERICAL_COLS,
        "unperturbed_columns_count": len(CATEGORICAL_COLS),
        "unperturbed_categorical_columns": CATEGORICAL_COLS,
    },
    "chance_baselines": {
        "random_top3_overlap": 3.0 / 15.0,  # 0.2000 (Hypergeometric E[X]/3 for N=15, K=3, n=3)
        "random_spearman": 0.0000,          # Expected rank correlation between random permutations
        "chance_robustness_v3": 0.5 * (3.0 / 15.0) + 0.5 * 0.0,  # 0.1000
    },
    "sigmas": {}
}

npy_save_dict = {
    "test_indices": np.array(test_indices, dtype=np.int32),
    "raw_scores": np.array(raw_scores, dtype=np.float32),
}

print(f"Loaded {n} applicants from robustness audit.")

for s in sigmas:
    sps = np.array([r[s]["mean_spearman"] for r in rob_records], dtype=np.float64)
    ovs = np.array([r[s]["mean_overlap"] for r in rob_records], dtype=np.float64)
    robs = np.array([r[s]["robustness_v3"] for r in rob_records], dtype=np.float64)

    npy_save_dict[f"{s}_spearman"] = sps
    npy_save_dict[f"{s}_overlap"] = ovs
    npy_save_dict[f"{s}_robustness_v3"] = robs

    mean_sp = float(np.mean(sps))
    median_sp = float(np.median(sps))
    std_sp = float(np.std(sps))
    min_sp = float(np.min(sps))
    max_sp = float(np.max(sps))

    mean_ov = float(np.mean(ovs))
    median_ov = float(np.median(ovs))
    std_ov = float(np.std(ovs))

    mean_rob = float(np.mean(robs))
    median_rob = float(np.median(robs))
    std_rob = float(np.std(robs))
    min_rob = float(np.min(robs))
    max_rob = float(np.max(robs))
    p5_rob = float(np.percentile(robs, 5))

    out_dict["sigmas"][s] = {
        "raw_spearman_per_applicant": [round(float(v), 4) for v in sps],
        "raw_overlap_per_applicant": [round(float(v), 4) for v in ovs],
        "raw_robustness_v3_per_applicant": [round(float(v), 4) for v in robs],
        "spearman": {
            "mean": mean_sp,
            "mean_rounded_4dec": round(mean_sp, 4),
            "median": median_sp,
            "median_rounded_4dec": round(median_sp, 4),
            "std": round(std_sp, 4),
            "min": round(min_sp, 4),
            "max": round(max_sp, 4),
        },
        "overlap": {
            "mean": mean_ov,
            "mean_rounded_4dec": round(mean_ov, 4),
            "median": median_ov,
            "median_rounded_4dec": round(median_ov, 4),
            "std": round(std_ov, 4),
            "min": round(float(np.min(ovs)), 4),
            "max": round(float(np.max(ovs)), 4),
        },
        "robustness_v3": {
            "mean": mean_rob,
            "mean_rounded_4dec": round(mean_rob, 4),
            "median": median_rob,
            "median_rounded_4dec": round(median_rob, 4),
            "std": round(std_rob, 4),
            "min": round(min_rob, 4),
            "max": round(max_rob, 4),
            "p5": round(p5_rob, 4),
        }
    }

    print(f"\n[{s}]:")
    print(f"  Spearman: Mean = {mean_sp:.6f} (rounded: {round(mean_sp, 4)}), Median = {median_sp:.6f} (rounded: {round(median_sp, 4)})")
    print(f"  Overlap:  Mean = {mean_ov:.6f} (rounded: {round(mean_ov, 4)}), Median = {median_ov:.6f} (rounded: {round(median_ov, 4)})")
    print(f"  Rob v3:   Mean = {mean_rob:.6f} (rounded: {round(mean_rob, 4)}), Median = {median_rob:.6f} (rounded: {round(median_rob, 4)})")

# Save files to reports/
reports_dir = os.path.join(PROJECT_ROOT, "reports")
json_out_path = os.path.join(reports_dir, "robustness_raw_arrays.json")
npy_out_path = os.path.join(reports_dir, "robustness_raw_arrays.npy")

with open(json_out_path, "w", encoding="utf-8") as f:
    json.dump(out_dict, f, indent=2)

np.save(npy_out_path, npy_save_dict)

print(f"\nSaved raw JSON to {json_out_path}")
print(f"Saved raw NPY to {npy_out_path}")
