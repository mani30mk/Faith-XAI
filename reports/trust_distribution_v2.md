# 🛡️ Faith-XAI: Trust Metrics Distribution Report (v2 Overhaul)

**Sample Size:** 100 Stratified Applicants (50 High Risk [prob >= 0.50], 50 Low Risk [prob < 0.50])  
**Metric Framework:** v2 (Relative Faithfulness vs Random Baseline, Scale-Free Spearman Robustness)  
**Execution Time:** 12.49 minutes  

---

## 1. Overall Metric Summary Statistics (v2)

| Metric | Min | 25% | Median | Mean | 75% | Max | Std |
|---|---|---|---|---|---|---|---|
| **Faithfulness v2** `(AUC_rand - AUC_shap) / AUC_rand` | 0.0 | 0.0 | **0.0212** | **0.0531** | 0.1011 | 0.2272 | 0.0629 |
| **Faithfulness v1** `1 - AUC_shap` (Legacy) | 0.3839 | 0.4611 | 0.5053 | 0.5028 | 0.5386 | 0.6365 | 0.0541 |
| **Robustness v2** `min(Spearman) / noise_ceiling` | 0.0217 | 0.7811 | **1.0** | **0.8562** | 1.0 | 1.0 | 0.2278 |
| **Overall Trust Score v2** `0.5*Faith + 0.5*Rob` | 0.0109 | 0.4043 | **0.5** | **0.4546** | 0.5304 | 0.6136 | 0.1197 |

---

## 2. Trust Label Distribution (v2)

| Label | Threshold | Count | Percentage |
|---|---|---|---|
| 🟢 **HIGH TRUST** | Trust >= 0.80 | 0 | 0.0% |
| 🟡 **MEDIUM TRUST** | 0.60 <= Trust < 0.80 | 2 | 2.0% |
| 🔴 **LOW TRUST** | Trust < 0.60 | 98 | 98.0% |

---

## 3. Subgroup Breakdown: High-Risk vs Low-Risk Applicants

| Subgroup | Sample Count | Mean Faithfulness v2 | Mean Robustness v2 | Mean Trust Score v2 | High / Med / Low Labels |
|---|---|---|---|---|---|
| **High Risk** (prob >= 0.50) | 50 | 0.0852 | 0.8542 | 0.4697 | 0 / 1 / 49 |
| **Low Risk** (prob < 0.50) | 50 | 0.021 | 0.8581 | 0.4395 | 0 / 1 / 49 |

---

## 4. Explainer Noise Floor & Stability Diagnostics

- **Explainer Noise Ceiling Mean:** `0.6458` (Median: `0.6518`)
- **Raw Min Spearman Correlation under Perturbation:** Mean = `0.6715`, Median = `0.6875`
- **Mean SHAP Deletion AUC:** `0.4972` vs **Random Baseline Deletion AUC:** `0.4945`
- **Key Takeaway:** Normalizing by the noise ceiling accounts for intrinsic sampling variance in KernelExplainer, providing an honest, scale-free measure of rank preservation under feature perturbation.
