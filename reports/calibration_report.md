# FAITH-XAI Calibration & Decision Cost Report

**Model Architecture:** 3-Layer MLP Retrained on Clean 64% Split  
**Evaluation Set:** Unseen 20% Test Set ($N = 61,503$)  
**Validation Set:** 16% Holdout ($N = 49,202$)  
**Decision Threshold on Raw Score:** $\tau^* = 0.51$  
**Calibrated Display Threshold:** $\tau_{\text{cal}} \approx 1/11 = 0.0909$ (for 10:1 cost ratio)  

---

## 1. Decision Cost Reconciliation Across Thresholds

Loss Function: $\text{Cost} = 10 \cdot \text{FN} + 1 \cdot \text{FP}$ (reflecting a 10:1 default-to-false-alarm cost ratio).

| Split | Threshold | False Negatives (FN) | False Positives (FP) | Total Cost | Precision | Recall | F1 Score |
|---|---|---|---|---|---|---|---|
| **Validation (16%)** | **$\tau^* = 0.51$** | **1,458** | **12,651** | **27,231** (Min) | 16.59% | 63.22% | 0.2628 |
| **Test (20%)** | **$\tau^* = 0.51$** | **1,820** | **16,095** | **34,295** | **16.35%** | **63.34%** | **0.2599** |
| **Test (20%)** | $\tau = 0.50$ | 1,671 | 17,536 | 34,246 | 15.81% | 66.34% | 0.2554 |
| **Test (20%)** | $\tau = 0.15$ | **28** | 54,398 | 54,678 | 8.32% | 99.44% | 0.1536 |

**Key Cost Takeaways:**
1. **Validation Cost Label:** **27,231** is explicitly the cost on the **16% validation carve-out** ($N=49,202$) where the grid search was conducted.
2. **Test Set Realization:** On the unseen test set ($N=61,503$), $\tau^*=0.51$ yields an empirical cost of **34,295**, reducing false alarms by **70.4%** (16,095 vs. 54,398) relative to the legacy $\tau=0.15$ threshold, with total cost slashed by **37.3%** (34,295 vs. 54,678).

---

## 2. Probability Calibration (16% Validation Fit, 20% Test Evaluation)

To ensure probabilities reflect empirical risk rates, Platt scaling (Sigmoid / Logistic) and Isotonic regression were fit exclusively on validation set logits/probabilities and evaluated on the test set.

### 2.1 Calibration Performance Comparison

| Method | Brier Score (Lower is Better) | Expected Calibration Error (ECE) | Model Complexity | Recommendation |
|---|---|---|---|---|
| **Uncalibrated Raw Score** | **0.2023** | **0.3486** | Direct sigmoid output | High discriminative power; decision boundary at $\tau^*=0.51$ |
| **Platt Scaling (Logistic)** | **0.0690** | **0.0021** | Parametric (2 params) | **PREFERRED**: Smooth monotonicity, robust out-of-sample |
| **Isotonic Regression** | **0.0690** | **0.0020** | Non-parametric (stepwise) | Slight fit advantage, but prone to stepwise flat-spots |

**Recommendation:**
In accordance with production criteria, **Platt Scaling is preferred** as Isotonic regression does not clearly outperform Platt on test Brier score (0.0690 vs. 0.0690) and Platt guarantees strict smooth monotonicity without risk of step-function plateaus.

### 2.2 Reliability Diagram (Calibration Curve, 10 Bins)

| Bin Mean Predicted | True Empirical Fraction (Uncalibrated) | True Empirical Fraction (Platt) | True Empirical Fraction (Isotonic) |
|---|---|---|---|
| 0.0771 | 0.0119 | 0.0465 | 0.0489 |
| 0.1607 | 0.0189 | 0.1406 | 0.1481 |
| 0.2530 | 0.0259 | 0.2403 | 0.2399 |
| 0.3496 | 0.0398 | 0.3546 | 0.3686 |
| 0.4541 | 0.0626 | 0.5368 | 0.4712 |

---

## 3. Serving Architecture
1. **Internal Decisions & SHAP Explanations:** Remain strictly on the raw model output score using `SCORE_THRESHOLD = 0.51`.
2. **Display Probability:** Serves the Platt-calibrated probability as a separate user-facing field (`calibrated_risk`).
3. **Calibrated Threshold:** Displayed with threshold $\tau_{\text{cal}} \approx 1/11 = 0.0909$, consistent with the 10:1 business default penalty.
