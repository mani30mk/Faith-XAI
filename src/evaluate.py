"""
src/evaluate.py
Model evaluation script computing AUC-ROC, PR-AUC, precision, recall, F1,
confusion matrix at thresholds 0.15 and 0.50, and probability distributions.
Exports to reports/model_eval.json and reports/model_eval.md.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import preprocess_data, get_target_and_features, transform_data, load_preprocessors
from src.config import DECISION_THRESHOLD, logger

def compute_metrics_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {
            "tn": cm[0][0], "fp": cm[0][1],
            "fn": cm[1][0], "tp": cm[1][1]
        }
    }

def evaluate_model():
    logger.info("Evaluating model on held-out test set...")
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "black_box_loan_model.keras")
    PREP_PATH = os.path.join(PROJECT_ROOT, "models")
    
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREP_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
    
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)
    
    # Stratified test split (identical to training split seed=42)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
    y_test_np = y_test.values
    
    y_prob = model.predict(X_test, verbose=0).reshape(-1)
    
    # Global ranking metrics
    auc_roc = float(roc_auc_score(y_test_np, y_prob))
    pr_auc = float(average_precision_score(y_test_np, y_prob))
    
    # Metrics at optimal threshold, 0.50, and legacy 0.15
    metrics_optimal = compute_metrics_at_threshold(y_test_np, y_prob, DECISION_THRESHOLD)
    metrics_050 = compute_metrics_at_threshold(y_test_np, y_prob, 0.50)
    metrics_015 = compute_metrics_at_threshold(y_test_np, y_prob, 0.15)
    
    # Percentiles of predicted probability distribution
    quantiles = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
    prob_distribution = {
        f"p{int(q*100)}": float(np.percentile(y_prob, q * 100))
        for q in quantiles
    }
    prob_distribution["mean"] = float(np.mean(y_prob))
    prob_distribution["std"] = float(np.std(y_prob))
    
    report_data = {
        "test_samples": len(y_test_np),
        "class_counts": {
            "negative_0": int((y_test_np == 0).sum()),
            "positive_1": int((y_test_np == 1).sum())
        },
        "auc_roc": round(auc_roc, 4),
        "pr_auc": round(pr_auc, 4),
        "decision_threshold": DECISION_THRESHOLD,
        "metrics_at_optimal": metrics_optimal,
        "metrics_at_0_50": metrics_050,
        "metrics_at_0_15": metrics_015,
        "predicted_probability_distribution": prob_distribution
    }
    
    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    json_path = os.path.join(reports_dir, "model_eval.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)
        
    md_content = f"""# 📊 Faith-XAI: Model Evaluation Report

**Dataset:** Home Credit Default Risk (`application_train.csv`)  
**Test set size:** {report_data['test_samples']:,} samples (Stratified 80/20 test split)  
**Defaulter (Class 1) count:** {report_data['class_counts']['positive_1']:,} ({report_data['class_counts']['positive_1']/report_data['test_samples']*100:.2f}%)  
**Non-Defaulter (Class 0) count:** {report_data['class_counts']['negative_0']:,} ({report_data['class_counts']['negative_0']/report_data['test_samples']*100:.2f}%)  

---

## 1. Discrimination Metrics

| Metric | Score | Note |
|---|---|---|
| **AUC-ROC** | **{report_data['auc_roc']}** | Overall discriminatory power across all thresholds |
| **PR-AUC (Avg Precision)** | **{report_data['pr_auc']}** | Precision-recall area (vital for severe class imbalance) |

---

## 2. Threshold Comparison: {DECISION_THRESHOLD} (Cost-Optimal) vs 0.50 vs 0.15 (Legacy)

| Metric | Optimal (tau = {DECISION_THRESHOLD}) | Standard (tau = 0.50) | Legacy (tau = 0.15) |
|---|---|---|---|
| **Precision** | {metrics_optimal['precision']:.4f} | {metrics_050['precision']:.4f} | {metrics_015['precision']:.4f} |
| **Recall (Sensitivity)** | **{metrics_optimal['recall']:.4f}** | {metrics_050['recall']:.4f} | {metrics_015['recall']:.4f} |
| **F1 Score** | {metrics_optimal['f1_score']:.4f} | {metrics_050['f1_score']:.4f} | {metrics_015['f1_score']:.4f} |
| **True Positives (TP)** | {metrics_optimal['confusion_matrix']['tp']:,} | {metrics_050['confusion_matrix']['tp']:,} | {metrics_015['confusion_matrix']['tp']:,} |
| **False Positives (FP)** | {metrics_optimal['confusion_matrix']['fp']:,} | {metrics_050['confusion_matrix']['fp']:,} | {metrics_015['confusion_matrix']['fp']:,} |
| **True Negatives (TN)** | {metrics_optimal['confusion_matrix']['tn']:,} | {metrics_050['confusion_matrix']['tn']:,} | {metrics_015['confusion_matrix']['tn']:,} |
| **False Negatives (FN)** | {metrics_optimal['confusion_matrix']['fn']:,} | {metrics_050['confusion_matrix']['fn']:,} | {metrics_015['confusion_matrix']['fn']:,} |

> [!NOTE]
> At `threshold = {DECISION_THRESHOLD}`, selected via validation-set cost minimization (10x FN + 1x FP), the model achieves an optimal balance between default detection (recall = {metrics_optimal['recall']*100:.1f}%) and false alarm reduction ({metrics_optimal['confusion_matrix']['fp']:,} FPs vs {metrics_015['confusion_matrix']['fp']:,} at tau=0.15).

---

## 3. Predicted Probability Distribution

| Statistic | Value |
|---|---|
| **Mean Probability** | {prob_distribution['mean']:.4f} |
| **Std Dev** | {prob_distribution['std']:.4f} |
| **Min (p0)** | {prob_distribution['p0']:.4f} |
| **25th percentile (p25)** | {prob_distribution['p25']:.4f} |
| **Median (p50)** | {prob_distribution['p50']:.4f} |
| **75th percentile (p75)** | {prob_distribution['p75']:.4f} |
| **90th percentile (p90)** | {prob_distribution['p90']:.4f} |
| **99th percentile (p99)** | {prob_distribution['p99']:.4f} |
| **Max (p100)** | {prob_distribution['p100']:.4f} |
"""
    md_path = os.path.join(reports_dir, "model_eval.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    logger.info(f"Evaluation complete! Saved reports to:\n  {json_path}\n  {md_path}")
    print(f"AUC-ROC: {auc_roc:.4f} | PR-AUC: {pr_auc:.4f} | Recall@{DECISION_THRESHOLD}: {metrics_optimal['recall']:.4f}")
    return report_data

if __name__ == "__main__":
    evaluate_model()
