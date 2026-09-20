# Threshold Selection Report (Validation Set)

## Method
- **3-way split:** train (64%) / validation (16%) / test (20%)
- **Cost function:** 10 x FN + 1 x FP
- **Sweep range:** 0.05 to 0.95 in 0.01 increments on validation set

## Result
- **Cost-optimal threshold:** tau* = **0.55**
- **Validation cost at tau*:** 26355

## Test Set Comparison

| Metric | tau* = 0.55 | tau = 0.15 (old) | tau = 0.50 (default) |
|---|---|---|---|
| **Precision** | 0.1734 | 0.0845 | 0.1545 |
| **Recall** | 0.6209 | 0.9889 | 0.6955 |
| **F1** | 0.2711 | 0.1557 | 0.2529 |
| **FN (missed defaults)** | 1882 | 55 | 1512 |
| **FP (false alarms)** | 14697 | 53183 | 18894 |
| **AUC-ROC** | 0.7426 | — | — |
| **PR-AUC** | 0.2284 | — | — |
