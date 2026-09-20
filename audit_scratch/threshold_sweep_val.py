"""
audit_scratch/threshold_sweep_val.py
Proper threshold selection using a VALIDATION set (not the test set).

3-way split:
  Full data → 80/20 (train_full / test, seed=42)
  train_full → 80/20 (train / val, seed=123)

Sweeps τ from 0.05 to 0.95 in 0.01 increments on the validation set.
Picks τ* that minimises expected cost = 10·FN + 1·FP.
Reports τ* performance on the held-out TEST set.

Outputs:
  reports/threshold_sweep_val.json
  reports/threshold_sweep_val.md
"""
import os, sys, json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_auc_score, average_precision_score
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import preprocess_data, get_target_and_features, transform_data, load_preprocessors


def metrics_at_threshold(y_true, y_prob, t):
    y_pred = (y_prob >= t).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": round(float(t), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def sweep(cost_fn=10.0, cost_fp=1.0):
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "black_box_loan_model.keras")
    PREP_PATH = os.path.join(PROJECT_ROOT, "models")

    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREP_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)

    # ---- 3-way split ----
    X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=123, stratify=y_train_full
    )

    X_val = transform_data(X_val_raw, imputer_num, imputer_cat, label_encoders, scaler)
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)

    y_val_np = y_val.values
    y_test_np = y_test.values

    prob_val = model.predict(X_val, verbose=0).reshape(-1)
    prob_test = model.predict(X_test, verbose=0).reshape(-1)

    print(f"Validation set: {len(y_val_np):,} samples ({(y_val_np==1).sum():,} defaults)")
    print(f"Test set:       {len(y_test_np):,} samples ({(y_test_np==1).sum():,} defaults)")

    # ---- Sweep on VALIDATION set ----
    thresholds = np.arange(0.05, 0.96, 0.01)
    val_results = []
    best_cost = float("inf")
    best_t = 0.5

    header = f"{'Thresh':>7} | {'Prec':>7} | {'Recall':>7} | {'F1':>7} | {'FN':>6} | {'FP':>6} | {'Cost':>10}"
    print(f"\n--- Validation Set Sweep ---")
    print(header)
    print("-" * len(header))

    for t in thresholds:
        m = metrics_at_threshold(y_val_np, prob_val, t)
        cost = m["fn"] * cost_fn + m["fp"] * cost_fp
        m["expected_cost"] = round(float(cost), 1)
        val_results.append(m)

        if cost < best_cost:
            best_cost = cost
            best_t = m["threshold"]

        print(f"{m['threshold']:7.2f} | {m['precision']:7.4f} | {m['recall']:7.4f} | "
              f"{m['f1']:7.4f} | {m['fn']:6d} | {m['fp']:6d} | {cost:10.1f}"
              f"{'  <-- BEST' if m['threshold'] == best_t and cost == best_cost else ''}")

    print(f"\nCost-optimal threshold on validation set: tau* = {best_t}")

    # ---- Evaluate tau* on TEST set ----
    test_m = metrics_at_threshold(y_test_np, prob_test, best_t)
    test_m["auc_roc"] = round(float(roc_auc_score(y_test_np, prob_test)), 4)
    test_m["pr_auc"] = round(float(average_precision_score(y_test_np, prob_test)), 4)
    test_cost = test_m["fn"] * cost_fn + test_m["fp"] * cost_fp
    test_m["expected_cost"] = round(float(test_cost), 1)

    # Also evaluate at old threshold (0.15) and default (0.50) on test set for comparison
    test_015 = metrics_at_threshold(y_test_np, prob_test, 0.15)
    test_050 = metrics_at_threshold(y_test_np, prob_test, 0.50)

    print(f"\n--- Test Set Performance ---")
    print(f"tau* = {best_t}:  Prec={test_m['precision']:.4f}  Recall={test_m['recall']:.4f}  "
          f"F1={test_m['f1']:.4f}  FN={test_m['fn']}  FP={test_m['fp']}  Cost={test_cost:.0f}")
    print(f"tau  = 0.15:  Prec={test_015['precision']:.4f}  Recall={test_015['recall']:.4f}  "
          f"F1={test_015['f1']:.4f}  FN={test_015['fn']}  FP={test_015['fp']}")
    print(f"tau  = 0.50:  Prec={test_050['precision']:.4f}  Recall={test_050['recall']:.4f}  "
          f"F1={test_050['f1']:.4f}  FN={test_050['fn']}  FP={test_050['fp']}")

    # ---- Save results ----
    report = {
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
        "validation_samples": len(y_val_np),
        "validation_defaults": int((y_val_np == 1).sum()),
        "test_samples": len(y_test_np),
        "test_defaults": int((y_test_np == 1).sum()),
        "optimal_threshold": best_t,
        "optimal_cost_on_val": best_cost,
        "test_at_optimal": test_m,
        "test_at_015": test_015,
        "test_at_050": test_050,
        "validation_sweep": val_results,
    }

    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    json_path = os.path.join(reports_dir, "threshold_sweep_val.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    md = f"""# Threshold Selection Report (Validation Set)

## Method
- **3-way split:** train (64%) / validation (16%) / test (20%)
- **Cost function:** {cost_fn:.0f} x FN + {cost_fp:.0f} x FP
- **Sweep range:** 0.05 to 0.95 in 0.01 increments on validation set

## Result
- **Cost-optimal threshold:** tau* = **{best_t}**
- **Validation cost at tau*:** {best_cost:.0f}

## Test Set Comparison

| Metric | tau* = {best_t} | tau = 0.15 (old) | tau = 0.50 (default) |
|---|---|---|---|
| **Precision** | {test_m['precision']} | {test_015['precision']} | {test_050['precision']} |
| **Recall** | {test_m['recall']} | {test_015['recall']} | {test_050['recall']} |
| **F1** | {test_m['f1']} | {test_015['f1']} | {test_050['f1']} |
| **FN (missed defaults)** | {test_m['fn']} | {test_015['fn']} | {test_050['fn']} |
| **FP (false alarms)** | {test_m['fp']} | {test_015['fp']} | {test_050['fp']} |
| **AUC-ROC** | {test_m.get('auc_roc', 'N/A')} | — | — |
| **PR-AUC** | {test_m.get('pr_auc', 'N/A')} | — | — |
"""
    md_path = os.path.join(reports_dir, "threshold_sweep_val.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"\nSaved to {json_path}")
    print(f"Saved to {md_path}")
    return report


if __name__ == "__main__":
    sweep()
