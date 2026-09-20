"""
audit_scratch/retrain_64.py
Retrains the model on a proper 64/16/20 three-way split.

Split topology:
  Full data → 80/20 (train_full / test, seed=42)
  train_full → 80/20 (train / val, seed=123)  → 64% train, 16% val

Preprocessors are fit on the 64% train split only.
Model uses val set as validation_data for early stopping.
Threshold sweep runs on the 16% val set.
Final evaluation runs on the 20% test set (touched once).
"""
import os, sys, json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data, get_target_and_features, fit_preprocessors,
    save_preprocessors, transform_data
)
from src.model import build_model, train_model, save_model

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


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


def main():
    print("=" * 60)
    print("RETRAIN ON 64% SPLIT (3-WAY: 64/16/20)")
    print("=" * 60)

    # 1. Load and preprocess
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)
    print(f"Total samples: {len(y):,} | Defaults: {(y==1).sum():,} ({(y==1).mean()*100:.2f}%)")

    # 2. Three-way split (same seeds as threshold_sweep_val.py)
    X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=123, stratify=y_train_full
    )

    print(f"\nSplit sizes:")
    print(f"  Train (64%): {len(y_train):,} samples ({(y_train==1).sum():,} defaults)")
    print(f"  Val   (16%): {len(y_val):,} samples ({(y_val==1).sum():,} defaults)")
    print(f"  Test  (20%): {len(y_test):,} samples ({(y_test==1).sum():,} defaults)")

    # 3. Fit preprocessors on TRAIN only (64%)
    print("\nFitting preprocessors on 64% train split...")
    X_train, imputer_num, imputer_cat, label_encoders, scaler = fit_preprocessors(X_train_raw)
    X_val = transform_data(X_val_raw, imputer_num, imputer_cat, label_encoders, scaler)
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
    save_preprocessors(scaler, label_encoders, imputer_num, imputer_cat)
    print("Preprocessors saved.")

    # 4. Train model with explicit validation_data
    print("\nTraining model (validation_data = val set)...")
    model = build_model(X_train.shape[1])
    history = train_model(
        model, X_train, y_train,
        X_val=X_val.values if hasattr(X_val, 'values') else X_val,
        y_val=y_val.values if hasattr(y_val, 'values') else y_val,
        epochs=20, batch_size=64
    )
    save_model(model)
    print("Model saved.")

    # 5. Training history summary
    print("\n--- Training History ---")
    for metric in history.history:
        vals = history.history[metric]
        print(f"  {metric}: {vals[-1]:.4f} (best: {min(vals) if 'loss' in metric else max(vals):.4f})")

    # 6. Threshold sweep on VALIDATION set
    print("\n--- Threshold Sweep on Validation Set ---")
    model = tf.keras.models.load_model(os.path.join(PROJECT_ROOT, "models", "black_box_loan_model.keras"))
    prob_val = model.predict(X_val, verbose=0).reshape(-1)
    prob_test = model.predict(X_test, verbose=0).reshape(-1)
    y_val_np = y_val.values if hasattr(y_val, 'values') else y_val
    y_test_np = y_test.values if hasattr(y_test, 'values') else y_test

    thresholds = np.arange(0.05, 0.96, 0.01)
    best_cost = float("inf")
    best_t = 0.5
    cost_fn, cost_fp = 10.0, 1.0

    for t in thresholds:
        m = metrics_at_threshold(y_val_np, prob_val, t)
        cost = m["fn"] * cost_fn + m["fp"] * cost_fp
        if cost < best_cost:
            best_cost = cost
            best_t = m["threshold"]

    print(f"Cost-optimal threshold on val set: tau* = {best_t}")
    print(f"Validation cost at tau*: {best_cost:.0f}")

    # 7. Test set evaluation at key thresholds
    print("\n--- Test Set Evaluation ---")
    test_optimal = metrics_at_threshold(y_test_np, prob_test, best_t)
    test_050 = metrics_at_threshold(y_test_np, prob_test, 0.50)
    test_015 = metrics_at_threshold(y_test_np, prob_test, 0.15)
    auc_roc = round(float(roc_auc_score(y_test_np, prob_test)), 4)
    pr_auc = round(float(average_precision_score(y_test_np, prob_test)), 4)

    print(f"AUC-ROC: {auc_roc} | PR-AUC: {pr_auc}")
    for label, m in [("tau*", test_optimal), ("0.50", test_050), ("0.15", test_015)]:
        print(f"  tau={label}: Prec={m['precision']:.4f} Recall={m['recall']:.4f} "
              f"F1={m['f1']:.4f} FN={m['fn']} FP={m['fp']}")

    # 8. Save results
    report = {
        "split": "64_16_20",
        "train_samples": len(y_train),
        "val_samples": len(y_val_np),
        "test_samples": len(y_test_np),
        "optimal_threshold": best_t,
        "optimal_cost_on_val": best_cost,
        "auc_roc": auc_roc,
        "pr_auc": pr_auc,
        "test_at_optimal": test_optimal,
        "test_at_050": test_050,
        "test_at_015": test_015,
        "training_epochs": len(history.history.get("loss", [])),
        "prob_distribution": {
            "mean": round(float(np.mean(prob_test)), 4),
            "std": round(float(np.std(prob_test)), 4),
            "p25": round(float(np.percentile(prob_test, 25)), 4),
            "p50": round(float(np.percentile(prob_test, 50)), 4),
            "p75": round(float(np.percentile(prob_test, 75)), 4),
        },
    }

    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    json_path = os.path.join(reports_dir, "retrain_64.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {json_path}")

    # Also update model_eval.json with new numbers
    from src.config import DECISION_THRESHOLD
    eval_data = {
        "test_samples": len(y_test_np),
        "class_counts": {
            "negative_0": int((y_test_np == 0).sum()),
            "positive_1": int((y_test_np == 1).sum()),
        },
        "auc_roc": auc_roc,
        "pr_auc": pr_auc,
        "decision_threshold": best_t,
        "split": "64_16_20",
        "metrics_at_optimal": test_optimal,
        "metrics_at_0_50": test_050,
        "metrics_at_0_15": test_015,
        "predicted_probability_distribution": {
            "mean": round(float(np.mean(prob_test)), 4),
            "std": round(float(np.std(prob_test)), 4),
        },
    }
    eval_path = os.path.join(reports_dir, "model_eval.json")
    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=2)
    print(f"Updated: {eval_path}")

    print("\n" + "=" * 60)
    print("RETRAIN COMPLETE")
    print("=" * 60)
    return report


if __name__ == "__main__":
    main()
