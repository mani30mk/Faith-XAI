# 🛡️ Faith-XAI: Trust Metrics Distribution Report (30 Applicants)

## 1. Summary Statistics

| Metric | Min | Median | Mean | Max |
|---|---|---|---|---|
| **Faithfulness (1 - Deletion AUC)** | 0.4352 | 0.5234 | 0.5179 | 0.6119 |
| **Robustness (1 - Sensitivity)** | 0.9292 | 0.9852 | 0.9821 | 0.9925 |
| **Overall Trust Score** | 0.7097 | 0.75 | 0.75 | 0.7969 |

---

## 2. Trust Label Distribution

| Label | Count | Percentage |
|---|---|---|
| **HIGH TRUST (>= 0.8)** | 0 | 0.0% |
| **MEDIUM TRUST (>= 0.6)** | 30 | 100.0% |
| **LOW TRUST (< 0.6)** | 0 | 0.0% |

---

## 3. Explainer Noise Floor Analysis
- **Average unperturbed KernelExplainer sampling noise floor:** `0.0137`
- **Max sampling noise floor:** `0.067`
- **Finding:** With `nsamples=200`, the sampling noise floor is ~0.0137, demonstrating that pinning the random seed prevents sampling noise from artificially degrading the robustness score.
