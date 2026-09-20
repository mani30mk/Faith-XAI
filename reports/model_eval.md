# 📊 Faith-XAI: Model Evaluation Report

**Dataset:** Home Credit Default Risk (`application_train.csv`)  
**Test set size:** 61,503 samples (Stratified 80/20 test split)  
**Defaulter (Class 1) count:** 4,965 (8.07%)  
**Non-Defaulter (Class 0) count:** 56,538 (91.93%)  

---

## 1. Discrimination Metrics

| Metric | Score | Note |
|---|---|---|
| **AUC-ROC** | **0.7426** | Overall discriminatory power across all thresholds |
| **PR-AUC (Avg Precision)** | **0.2284** | Precision-recall area (vital for severe class imbalance) |

---

## 2. Threshold Comparison: 0.15 vs 0.50

| Metric | Threshold = 0.15 (Operational) | Threshold = 0.50 (Standard) |
|---|---|---|
| **Precision** | 0.0845 | 0.1545 |
| **Recall (Sensitivity)** | **0.9889** | 0.6955 |
| **F1 Score** | 0.1557 | 0.2529 |
| **True Positives (TP)** | 4,910 | 3,453 |
| **False Positives (FP)** | 53,183 | 18,894 |
| **True Negatives (TN)** | 3,355 | 37,644 |
| **False Negatives (FN)** | 55 | 1,512 |

> [!NOTE]
> At `threshold = 0.15`, the model prioritizes identifying defaulters (recall = 98.9%), preventing costly defaults, whereas `threshold = 0.50` misses over 30.5% of defaults due to the base-rate skew.

---

## 3. Predicted Probability Distribution

| Statistic | Value |
|---|---|
| **Mean Probability** | 0.4366 |
| **Std Dev** | 0.1881 |
| **Min (p0)** | 0.0000 |
| **25th percentile (p25)** | 0.2971 |
| **Median (p50)** | 0.4257 |
| **75th percentile (p75)** | 0.5759 |
| **90th percentile (p90)** | 0.6992 |
| **99th percentile (p99)** | 0.8473 |
| **Max (p100)** | 0.9419 |
