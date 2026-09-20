"""
audit_scratch/part3_experiments.py

Experiment scripts for Part 3 measurements.
Cannot run in current environment due to:
  1. SHAP incompatible with NumPy 2.x
  2. No trained model (models/ directory missing)
  3. No dataset (application_train.csv missing)

To fix environment:
  pip install numpy<2 shap>=0.42

Then run:
  python audit_scratch/part3_experiments.py
"""
import sys, os, types

# Monkey-patch numba (same approach as run_audit.py)
fake_numba = types.ModuleType('numba')
def identity_decorator(*args, **kwargs):
    if args and callable(args[0]):
        return args[0]
    def wrapper(func):
        return func
    return wrapper
fake_numba.njit = identity_decorator
fake_numba.jit = identity_decorator
fake_numba.prange = range
fake_numba.config = types.SimpleNamespace(DISABLE_JIT=True)
sys.modules['numba'] = fake_numba
sys.modules['numba.core'] = types.ModuleType('numba.core')
sys.modules['numba.core.types'] = types.ModuleType('numba.core.types')

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import json
import time
import joblib
import tensorflow as tf

from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data, get_target_and_features, fit_preprocessors,
    FEATURE_NAMES, preprocess_input
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "audit_scratch", "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_everything():
    import shap
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "black_box_loan_model.keras")
    PREP_PATH = os.path.join(PROJECT_ROOT, "models")
    model = tf.keras.models.load_model(MODEL_PATH)
    from src.preprocessing import transform_data, load_preprocessors
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREP_PATH)
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train = transform_data(X_train_raw, imputer_num, imputer_cat, label_encoders, scaler)
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
    X_train_np = X_train.values
    background = shap.sample(X_train_np, 100)
    background_mean = np.mean(X_train_np, axis=0)
    def model_predict(x):
        return model.predict(x, verbose=0).reshape(-1)
    explainer = shap.KernelExplainer(model_predict, background)
    return (model, scaler, label_encoders, imputer_num, imputer_cat,
            explainer, background_mean, X_train, X_test, y_train, y_test)


def experiment_3a(model, X_test, y_test):
    print("\\n" + "="*60)
    print("EXPERIMENT 3a: Model Quality")
    print("="*60)
    y_pred_prob = model.predict(X_test.values, verbose=0).reshape(-1)
    results = {}
    for threshold in [0.15, 0.5]:
        y_pred = (y_pred_prob >= threshold).astype(int)
        auc = roc_auc_score(y_test, y_pred_prob)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        results[f"threshold_{threshold}"] = {
            "auc_roc": round(auc, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4),
            "confusion_matrix": cm.tolist()
        }
        print(f"\\n--- Threshold = {threshold} ---")
        print(f"AUC-ROC: {auc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")
        print(f"Confusion Matrix:\\n{cm}")
    pcts = np.percentile(y_pred_prob, [5, 50, 95])
    print(f"\\nProb dist: mean={y_pred_prob.mean():.4f}, p5={pcts[0]:.4f}, p50={pcts[1]:.4f}, p95={pcts[2]:.4f}")
    results["probability_distribution"] = {
        "mean": round(float(y_pred_prob.mean()), 4),
        "p5": round(float(pcts[0]), 4), "p50": round(float(pcts[1]), 4), "p95": round(float(pcts[2]), 4)
    }
    with open(os.path.join(OUTPUT_DIR, "3a_model_quality.json"), "w") as f:
        json.dump(results, f, indent=2)
    return y_pred_prob


if __name__ == "__main__":
    print("Loading model, preprocessors, and SHAP explainer...")
    try:
        (model, scaler, label_encoders, imputer_num, imputer_cat,
         explainer, background_mean, X_train, X_test, y_train, y_test) = load_everything()
    except Exception as e:
        print(f"\\nCannot run experiments: {e}")
        print("Fix: pip install 'numpy<2' 'shap>=0.42'")
        print("Fix: Ensure models/ directory and application_train.csv exist")
        sys.exit(1)
    y_pred_prob = experiment_3a(model, X_test, y_test)
    print("\\n" + "="*60)
    print(f"EXPERIMENTS COMPLETE. Results in: {OUTPUT_DIR}")
    print("="*60)
