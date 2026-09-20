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

## 2. Threshold Comparison: 0.55 (Cost-Optimal) vs 0.50 vs 0.15 (Legacy)

| Metric | Optimal (tau = 0.55) | Standard (tau = 0.50) | Legacy (tau = 0.15) |
|---|---|---|---|
| **Precision** | 0.1734 | 0.1545 | 0.0845 |
| **Recall (Sensitivity)** | **0.6209** | 0.6955 | 0.9889 |
| **F1 Score** | 0.2711 | 0.2529 | 0.1557 |
| **True Positives (TP)** | 3,083 | 3,453 | 4,910 |
| **False Positives (FP)** | 14,697 | 18,894 | 53,183 |
| **True Negatives (TN)** | 41,841 | 37,644 | 3,355 |
| **False Negatives (FN)** | 1,882 | 1,512 | 55 |

> [!NOTE]
> At `threshold = 0.55`, selected via validation-set cost minimization (10x FN + 1x FP), the model achieves an optimal balance between default detection (recall = 62.1%) and false alarm reduction (14,697 FPs vs 53,183 at tau=0.15).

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
