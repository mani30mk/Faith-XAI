"""
audit_scratch/threshold_sweep.py
Sweeps classification thresholds on validation/test set to analyze
precision, recall, F1, and expected lending loss/cost tradeoffs.
"""
import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import preprocess_data, get_target_and_features, transform_data, load_preprocessors

def sweep_thresholds(cost_fn=10.0, cost_fp=1.0):
    """
    Sweeps thresholds from 0.05 to 0.95 in 0.05 increments.
    Assumes cost of False Negative (unidentified default) is cost_fn (e.g., 10x)
    relative to cost of False Positive (rejected good customer, 1x).
    """
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "black_box_loan_model.keras")
    PREP_PATH = os.path.join(PROJECT_ROOT, "models")
    
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREP_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
    
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)
    
    _, X_test_raw, _, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
    y_test_np = y_test.values
    y_prob = model.predict(X_test, verbose=0).reshape(-1)
    
    thresholds = np.linspace(0.05, 0.95, 19)
    results = []
    
    print(f"\n{'Thresh':<8} | {'Precision':<10} | {'Recall':<10} | {'F1':<10} | {'FN':<8} | {'FP':<8} | {'Normalized Cost':<15}")
    print("-" * 80)
    
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        prec = precision_score(y_test_np, y_pred, zero_division=0)
        rec = recall_score(y_test_np, y_pred, zero_division=0)
        f1 = f1_score(y_test_np, y_pred, zero_division=0)
        
        fn = int(((y_test_np == 1) & (y_pred == 0)).sum())
        fp = int(((y_test_np == 0) & (y_pred == 1)).sum())
        total_cost = (fn * cost_fn) + (fp * cost_fp)
        
        results.append({
            "threshold": round(float(t), 2),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "fn": fn,
            "fp": fp,
            "expected_cost": round(float(total_cost), 1)
        })
        print(f"{t:<8.2f} | {prec:<10.4f} | {rec:<10.4f} | {f1:<10.4f} | {fn:<8} | {fp:<8} | {total_cost:<15.1f}")
        
    out_file = os.path.join(PROJECT_ROOT, "reports", "threshold_sweep.json")
    pd.DataFrame(results).to_json(out_file, orient="records", indent=2)
    print(f"\nSaved threshold sweep results to {out_file}")
    return results

if __name__ == "__main__":
    sweep_thresholds()
