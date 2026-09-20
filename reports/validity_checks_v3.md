# FAITH-XAI Trust Metric Redesign (v3) & Negative Controls Audit

**Metric Version:** v3 (Retaining v1 & v2 for backward compatibility)  
**Model:** Retrained 3-Layer MLP on Clean 64% Split  
**Raw Decision Threshold:** `SCORE_THRESHOLD = 0.51`  
**Calibrated Risk Display:** `CALIBRATED_THRESHOLD = 0.088741` ($\text{Platt}(0.51) \approx 1/11$)  
**Test Cohort:** 100 Applicants (50 High Risk $\ge 0.51$, 50 Low Risk $< 0.51$)  
**Robustness Cohort:** 30 Applicants (15 High Risk, 15 Low Risk, $n_{\text{samples}}=1000$, 10 runs/$\sigma$)  

---

## 1. Metric Formulations: v3 Redesign

| Metric | Formulation | Description & Advancement |
|---|---|---|
| **Faithfulness v3 (Primary Criterion)** | $\text{Percentile Rank}_{C(15, 3)}(\Delta_{\text{SHAP}}) \ge 0.95$ | **Primary Pass Criterion:** Rank of SHAP top-3 signed drop among all $\binom{15}{3} = 455$ exhaustive subsets. Pass threshold $\ge 0.95$ means explanation is in top 5% of all feature combinations. |
| **Faithfulness v3 (Secondary Criteria)** | $k=5$, Mean $(k=3, 5)$, Oracle Ratio | Secondary evaluations: $k=5$ percentile rank among $\binom{15}{5} = 3003$ subsets, joint mean rank, and unclipped oracle ratio $\Delta_{\text{SHAP}} / \Delta_{\text{oracle}}$. |
| **Signed Prediction Drop** | $\text{sign}(p_0 - \tau^*) \cdot (p_0 - p_k)$ | High Risk ($p_0 \ge \tau^*$): positive when risk drops. Low Risk ($p_0 < \tau^*$): positive when protective features are removed and risk rises. |
| **Robustness v3** | $0.5 \cdot \overline{\text{Overlap}}_{3} + 0.5 \cdot \max(0, \bar{\rho}_{\text{Spearman}})$ | Equal blend of Top-3 feature identity conservation and Spearman rank correlation under noise. Headline reported at **$\sigma=0.10$** ($n_{\text{samples}}=1000$). |
| **Noise Application Scope** | Numerical features only (8 features) | Perturbation is applied strictly to continuous numeric features (`AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `YEARS_BIRTH`, `YEARS_EMPLOYED`, `EXT_SOURCE_2`, `EXT_SOURCE_3`). Categorical features (7 columns) receive zero noise to preserve valid category space. |
| **Trust Evaluation Standard** | Per-applicant non-parametric $\ge 0.95$ | **No combined HIGH/MEDIUM/LOW categorical label**; continuous scores and per-applicant percentile ranks reported directly. |

---

## 2. Non-Parametric Faithfulness Standard: Percentile $\ge 0.95$

Rather than imposing an empirical sample cutoff, the evaluation criterion requires an applicant's explanation to achieve a **percentile rank $\ge 0.95$** (ranking in the top 5% of all possible combinatorial subsets for that specific applicant).

### 2.1 Pass Rates on 100 Test Applicants
- **Primary Pass Criterion:** **Real SHAP ($k=3$) $\ge 0.95$** achieves **38.0%** pass rate.
- **Secondary Criteria:** $k=5 \ge 0.95$ (24.0%), Joint Mean $(k=3, 5) \ge 0.95$ (28.0%), Conjunction ($k=3 \text{ and } k=5 \ge 0.95$) (19.0%).

| Explanation / Metric | Subsets Evaluated | Overall Pass Rate ($N=100$) | High Risk Pass ($n=50$) | Low Risk Pass ($n=50$) | Criterion Hierarchy |
|---|---|---|---|---|---|
| **Real SHAP ($k=3$)** | $\binom{15}{3} = 455$ | **38.0%** (38 / 100) | 23 / 50 (46.0%) | 15 / 50 (30.0%) | **Primary Pass Criterion** |
| **Real SHAP ($k=5$)** | $\binom{15}{5} = 3003$ | **24.0%** (24 / 100) | 12 / 50 (24.0%) | 12 / 50 (24.0%) | Secondary Criterion |
| **Primary Faithfulness (Mean $k=3, 5$)** | Joint Combinations | **28.0%** (28 / 100) | 17 / 50 (34.0%) | 11 / 50 (22.0%) | Secondary Criterion |
| **Both $k=3$ and $k=5 \ge 0.95$** | Joint Conjunction | **19.0%** (19 / 100) | 10 / 50 (20.0%) | 9 / 50 (18.0%) | Secondary Criterion |
| **Global Ranking Baseline ($k=3$)** | $\binom{15}{3} = 455$ | 30.0% (30 / 100) | 18 / 50 | 12 / 50 | Comparative Baseline |
| **(a) Shuffled SHAP Control ($k=3$)** | $\binom{15}{3} = 455$ | **1.0%** (1 / 100) | 1 / 50 | 0 / 50 | Negative Control ($\alpha=0.05$ type-I error) |
| **(b) Reversed SHAP Control ($k=3$)** | $\binom{15}{3} = 455$ | **0.0%** (0 / 100) | 0 / 50 | 0 / 50 | Negative Control (Inverse ordering) |

**Key Finding:** Real SHAP achieves a 38% pass rate at $k=3$ against this rigorous standard. Shuffled SHAP has a 1% false positive rate (in line with $\alpha = 0.05$ type-I error), and Reversed SHAP achieves 0% pass rate.

---

## 3. Faithfulness v3 Distributions on 100 Test Applicants

Evaluated against exhaustive combinatorial baselines ($C(15, 3) = 455$, $C(15, 5) = 3003$):

### 3.1 Primary Metric & Negative Control Comparison
| Method | Mean Percentile Rank | Median Percentile Rank | Mean Oracle Ratio | Wilcoxon vs. Real |
|---|---|---|---|---|
| **Real SHAP (Local)** | **0.7784** (Top 22.2%) | **0.8360** | **0.5401** | — |
| **Global Ranking Baseline** | 0.6941 | 0.7187 | 0.4287 | $p = 1.1827 \times 10^{-3}$ |
| **(a) Shuffled SHAP Control** | 0.4710 ($\approx 0.50$ Null) | 0.4682 | 0.1770 | $p = 1.9599 \times 10^{-13}$ |
| **(b) Reversed SHAP Control** | 0.3527 (Inverted) | 0.3168 | 0.0768 | $p = 1.0087 \times 10^{-16}$ |

### 3.2 Cohort Stratification
- **High Risk ($p_0 \ge 0.51$, $n=50$):** Mean Percentile Rank = **0.7937**, Median = **0.8480**, Beats Random Baseline = **87%** ($k=3$).
- **Low Risk ($p_0 < 0.51$, $n=50$):** Mean Percentile Rank = **0.7631**, Median = **0.8183**, Beats Random Baseline = **90%** ($k=5$).

The signed drop formulation resolves the directional deletion curve asymmetry: both High Risk (0.7937) and Low Risk (0.7631) exhibit strong faithfulness over random feature deletion.

---

## 4. Robustness v3 Sweep & Headline Benchmark ($\sigma = 0.10$)

Evaluated across 30 applicants from the retrained model test cohort with $n_{\text{samples}} = 1000$ (10 runs per $\sigma$).
**Perturbed Features (8 Numerical):** `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `YEARS_BIRTH`, `YEARS_EMPLOYED`, `EXT_SOURCE_2`, `EXT_SOURCE_3`.
**Unperturbed Features (7 Categorical):** Zero noise added.

Raw per-applicant arrays are dumped to `reports/robustness_raw_arrays.json` and `reports/robustness_raw_arrays.npy`.

| Perturbation Scale ($\sigma$) | Mean Top-3 Overlap | Median Overlap | Mean Spearman ($r_s$) | Median Spearman | Robustness v3 Score |
|---|---|---|---|---|---|
| **$\sigma = 0.00$ (Deterministic Control)** | **1.0000** | 1.0000 | **1.0000** | 1.0000 | **1.0000** |
| **$\sigma = 0.01$ (Standard Noise)** | **0.9967** | 1.0000 | **0.9151** | **0.9436** | **0.9559** |
| **$\sigma = 0.05$** | **0.9600** | 0.9667 | **0.7086** | 0.7303 | **0.8343** |
| **$\sigma = 0.10$ (HEADLINE BENCHMARK)** | **0.9289** | **0.9667** | **0.5645** | **0.5827** | **0.7467** |
| **$\sigma = 0.20$ (Stress Scale)** | **0.8722** | 0.8667 | **0.4253** | 0.4357 | **0.6488** |
| **Chance Baseline (Random Ranking)** | **0.2000** | 0.2000 | **0.0000** | 0.0000 | **0.1000** |

> **Note on $\sigma=0.01$ Spearman 4-decimal match:**  
> The mean Spearman at $\sigma=0.01$ for the retrained model test cohort is **0.915107** (rounds to 0.9151), while the old cohort mean was **0.915097** (also rounded to 0.9151). This 4-decimal match is a numerical coincidence: the median Spearman changed from 0.9509 to **0.9436**, and the underlying 30-applicant arrays are completely distinct (see `reports/robustness_raw_arrays.json`).

### Headline Takeaways at $\sigma = 0.10$:
- **Mean Robustness v3:** **0.7467** (Median **0.7470**) vs. **0.1000** Chance Baseline ($7.5\times$ above chance).
- **Top-3 Feature Identity Conservation:** **92.89%** of top-3 drivers remain intact under $\sigma=0.10$ noise vs. **20.00%** Chance Baseline ($4.6\times$ above chance).
- **Spearman Correlation:** Mean rank correlation of **0.5645** vs. **0.0000** Chance Baseline confirms robust ordering persistence.
- **Empirical Bounds:** Minimum $= 0.5009$, Maximum $= 0.9593$, 5th percentile $= 0.5736$.

---

## 5. Verification Matrix & Pytest Acceptance Criteria

| Check | Scope | Criterion | Result | Status |
|---|---|---|---|---|
| **Oracle Upper Bound** | **Per-Applicant (ALL 100)** | $\Delta_{\text{oracle}} \ge \Delta_{\text{SHAP}} - 10^{-6}$ for $k=3, 5$ | Satisfied on 100/100 | **PASS** |
| **$\sigma=0$ Determinism** | **Per-Applicant (ALL 30)** | $\text{Overlap}=1.0, r_s=1.0$ | Satisfied on 30/30 | **PASS** |
| **Beats Random Baseline** | Aggregate (Cohort) | $\ge 70\%$ of applicants beat random | **87%** ($k=3$), **90%** ($k=5$) | **PASS** |
| **Paired Wilcoxon Real vs. Random** | Aggregate (Cohort) | $p < 0.01$ | $p = 3.9649 \times 10^{-14}$ | **PASS** |
| **Shuffled Null Centering** | Aggregate (Cohort) | Mean percentile $\approx 0.50$ (0.40 - 0.60) | **0.4710** | **PASS** |
| **Reversed Inversion** | Aggregate (Cohort) | Mean percentile $< 0.40$ | **0.3527** | **PASS** |
| **Real vs. Global Baseline** | Aggregate (Cohort) | Real SHAP exceeds Global ranking ($p < 0.01$) | $p = 1.1827 \times 10^{-3}$ | **PASS** |
| **Decision Agreement** | Per-Applicant Domain | Raw decision ($\ge 0.51$) agrees with Calibrated ($\ge 0.0887$) | 100% Agreement | **PASS** |
| **No Combined Label** | API & UI | No combined HIGH/MEDIUM/LOW categorical label | Verified | **PASS** |
| **Explainer Seeding** | API | Deterministic reproducible feature rankings | Verified | **PASS** |
