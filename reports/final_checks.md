# FAITH-XAI Technical Audit & Final Verification Report (v3.0)

**Date & Time:** September 20, 2026  
**Environment:** Windows 11 Home, 12th Gen Intel(R) Core(TM) i5-12500H (12 cores, 16 logical processors), 8 GB RAM  
**Python Runtime:** Python 3.10.11 (`venv`)  
**Scope:** Strict verification, alignment, reproducible testing, and documentation cleanup.

---

## 1. CHECK 1: Cohort Overlap ($\sigma=0.01$ Spearman Match)

### 1.1 Objective
Verify applicant index overlap between the old pre-retrain robustness cohort ([`reports/validity_checks.json`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/reports/validity_checks.json)) and the new retrained model robustness cohort ([`reports/robustness_raw_arrays.json`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/reports/robustness_raw_arrays.json)).

### 1.2 Exact Inspection Command Run
```powershell
.\venv\Scripts\python.exe -c "
import json
with open('reports/validity_checks.json') as f:
    d1 = json.load(f)
idx1 = [r['idx'] for r in d1['robustness_sweep']['records']]

with open('reports/robustness_raw_arrays.json') as f:
    d2 = json.load(f)
idx2 = d2['metadata']['test_applicant_indices']

shared = set(idx1).intersection(set(idx2))
print('d1 count:', len(idx1), 'd2 count:', len(idx2))
print('Shared count:', len(shared))
print('Shared indices:', shared)
"
```

### 1.3 Results & Numbers
- **Old Robustness Cohort Indices ($N=30$):**
  `[51322, 10100, 37653, 26062, 28182, 1594, 23231, 707, 6332, 51164, 10675, 3123, 37021, 16248, 30378, 30129, 56253, 46617, 17100, 25645, 45447, 45856, 54650, 8064, 32760, 14947, 37522, 8768, 15013, 53690]`
- **New Robustness Cohort Indices ($N=30$):**
  `[40444, 55147, 59876, 40992, 40468, 38115, 9653, 26396, 45923, 47192, 19801, 53740, 1437, 16430, 17402, 26896, 52578, 20667, 54166, 6600, 30098, 3057, 12044, 55165, 2733, 22648, 39580, 51609, 57709, 16941]`
- **Shared Indices Count:** **0 / 30 (0.0% overlap)**.
- **Overlap with Old 100-Applicant Cohort:** Also **0 / 100 (0.0% overlap)**.
- **Shared Applicant Comparison:** Since the intersection is completely empty ($\emptyset$), no per-applicant elements could be paired.
- **Reason for 4-Decimal Mean Match:**
  - Old cohort Mean Spearman: `0.915096666...` $\to$ **0.9151**
  - New cohort Mean Spearman: `0.915106666...` $\to$ **0.9151**
  - The 4-decimal match is purely a mathematical coincidence of rounding across completely disjoint applicant samples. Their median Spearmans are substantially distinct (**0.9509** in old cohort vs. **0.9436** in new cohort).
- **Cohort Resampling Decision:** Since 0% is well below the 30% threshold, the cohort is already 100% disjoint. Resampling is unnecessary.

---

## 2. CHECK 2: Served Explainer vs. Evaluated Explainer

### 2.1 Configuration Comparison Matrix
The table below compares parameter values between the active serving path (`app.py` `/explain`) and the offline audit evaluation scripts (`audit_scratch/run_v3_evaluation.py` & `audit_scratch/regenerate_cohort_and_calibrate.py`):

| Parameter | Flask `/explain` Path | Offline Evaluation Scripts | Status / Alignment |
|---|---|---|---|
| **Base Training Split** | 64% Train Split ($N=196,806$) | 64% Train Split ($N=196,806$) | **Aligned** (updated `app.py` to 64% split) |
| **Background Sample Size** | 100 samples | 100 samples | **Identical** |
| **Background Sampling Method** | `shap.sample(X_train_np, 100, random_state=42)` | `shap.sample(X_train_np, 100, random_state=42)` | **Aligned** (pinned `random_state=42` in `app.py`) |
| **Base SHAP `nsamples`** | `200` | `1000` | **Documented latency tradeoff** (~2.5 s vs. ~25 s) |
| **Online Robustness Runs** | `3` runs at $\sigma=0.10$ | `10` runs across 5 sigmas | **Documented latency tradeoff** |
| **Robustness `nsamples`** | `100` | `1000` | **Documented latency tradeoff** |
| **Robustness Headline $\sigma$** | `0.10` | `0.10` (headline of $\{0.0, 0.01, 0.05, 0.10, 0.20\}$) | **Identical Headline** |
| **Noise Columns** | Continuous numeric only (8 columns) | Continuous numeric only (8 columns) | **Identical** |
| **Categorical Columns** | 0 noise (7 columns untouched) | 0 noise (7 columns untouched) | **Identical** |
| **Explainer Lock / Seeding** | `with explainer_lock:` + `seed=42` | `seed=42` (sequential batch) | **Identical & Thread-Safe** |

### 2.2 Alignment & Documentation Actions
1. Updated `initialize()` in [`app.py`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/app.py) so that `background` is sampled strictly from the 64% training split with `random_state=42`.
2. Documented the latency-optimized serving profile (`nsamples=200`, `runs=3, nsamples=100`) versus the offline research audit profile (`nsamples=1000`, `runs=10, nsamples=1000`) in [`README.md`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/README.md) and [`CHANGELOG.md`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/CHANGELOG.md).

---

## 3. CHECK 3: Reproducibility After RNG Change

### 3.1 Objective
Verify that `shap.KernelExplainer` and the `/explain` endpoint produce identical SHAP vectors, feature rankings, faithfulness percentiles, and stability scores when called consecutively on the same applicant inputs.

### 3.2 Exact Test Command Run
Executed [`audit_scratch/test_explain_reproducibility.py`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/audit_scratch/test_explain_reproducibility.py) against active server:
```powershell
.\venv\Scripts\python.exe audit_scratch/test_explain_reproducibility.py
```

### 3.3 Test Results on 5 Distinct Applicants
| Applicant Profile | Risk Group | Top Features Match | Faithfulness Percentile Match | Top-3 Stability Match |
|---|---|---|---|---|
| **Applicant 1 (Default Profile)** | Moderate | **True** (Identical) | **True** (`0.8418` vs `0.8418`) | **True** (`0.7778` vs `0.7778`) |
| **Applicant 2 (High Risk / Low Income)** | High Risk | **True** (Identical) | **True** (`1.0000` vs `1.0000`) | **True** (`1.0000` vs `1.0000`) |
| **Applicant 3 (Low Risk / High Assets)** | Low Risk | **True** (Identical) | **True** (`0.9978` vs `0.9978`) | **True** (`1.0000` vs `1.0000`) |
| **Applicant 4 (Revolving Loan)** | Low Risk | **True** (Identical) | **True** (`0.0945` vs `0.0945`) | **True** (`0.6667` vs `0.6667`) |
| **Applicant 5 (Pensioner Profile)** | Low Risk | **True** (Identical) | **True** (`0.1956` vs `0.1956`) | **True** (`0.8889` vs `0.8889`) |

**Overall Reproducibility Result: 100% PASS across all 5 applicants.**

### 3.4 Automated Pytest Integration
Added `test_explainer_multi_applicant_reproducibility` to [`tests/test_api.py`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/tests/test_api.py) decorated with `@pytest.mark.slow`.

---

## 4. CLEANUP Verification

### 4.1 UI Badge Rewording
- In [`static/js/main.js`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/static/js/main.js), reworded badge text:
  ```javascript
  faithBadge.textContent = faithVal >= 0.95 ? 'In top 5% of feature sets' : `Top ${Math.max(1, 100 - faithPct)}%`;
  ```

### 4.2 Known Limitations Added to README
Added section `## ⚠️ Known Limitations` to [`README.md`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/README.md) detailing:
1. Off-distribution mean-replacement deletion.
2. Single-dataset evaluation scope (Home Credit Default Risk).
3. Audit sample sizes (100 faithfulness cohort / 30 robustness cohort).
4. Absence of formal demographic fairness audit.
5. Presence of `CODE_GENDER` as an active input feature.
6. Lack of causal ground-truth for model-fidelity explanation metrics.
7. Serialized serving lock with single-worker queuing throughput (~2.5 s per explanation).

### 4.3 Benchmark Machine Specifications
Documented in `README.md` and report:
- **Host:** Intel(R) Core(TM) i5-12500H (12 Cores: 4P + 8E, 16 Threads, up to 4.5 GHz)
- **RAM:** 8.0 GB DDR4/DDR5
- **OS:** Windows 11 Home 64-bit

### 4.4 Test Suite Execution
- **Fast CI Suite:**
  ```powershell
  .\venv\Scripts\pytest.exe -m "not slow" -v
  ```
  **Result:** `30 passed, 6 deselected in 19.94s`.
- **Full Test Suite:**
  ```powershell
  .\venv\Scripts\pytest.exe -v
  ```
  **Result:** `36 passed in 36.90s` (100% pass rate).

---

## 5. Summary of Numbers That Changed Across v3.0

| Metric / Item | Previous Value | Reconciled v3.0 Value | Rationale |
|---|---|---|---|
| **Decision Threshold** | `0.55` | `0.51` | Cost-optimal minimum on 16% validation split (Val Cost = 27,231) |
| **Calibrated Display Threshold** | N/A | `0.088741` | Exact $\text{Platt}(0.51) \approx 1/11$; 100% raw-calibrated agreement |
| **Test Set AUC-ROC / PR-AUC** | `0.7426 / 0.2284` | `0.7373 / 0.2192` | Re-evaluated on retrained 64% train split model |
| **Test Set Cost ($\tau^* = 0.51$)** | `33,517` | `34,295` | Reconciled from test confusion matrix ($\text{FN}=1,820, \text{FP}=16,095$) |
| **Test Defaults Captured** | `62.09%` (3,083) | `63.34%` (3,145 / 4,965) | Reconciled test detection rate |
| **$\sigma=0.01$ Overlap** | `0.9789` | `0.9967` | Evaluated on fresh retrained model cohort ($N=30$) |
| **$\sigma=0.01$ Median Spearman** | `0.9509` | `0.9436` | Recomputed from raw 30-applicant array dump |
| **Headline Robustness Scale** | `0.70` cutoff | $\sigma = 0.10$ | Top-3 Overlap = 0.9289, Spearman = 0.5645, Robustness = 0.7467 |
| **Chance Robustness Baseline** | Not reported | Overlap = 0.2000, Spearman = 0.0000, Robustness = 0.1000 | Hypergeometric & random permutation expectation |
| **Faithfulness Pass Standard** | Empirical cut-off | $k=3$ Percentile $\ge 0.95$ | 38% real pass rate vs. 1% shuffled null, 0% reversed |
| **Composite Trust Score** | $0.5 \cdot F + 0.5 \cdot R$ | **REMOVED** | Decoupled individual metrics surfaced directly |
| **UI Badge Text** | `Pass (Top 5%)` | `In top 5% of feature sets` | Governance-focused copy refinement |
