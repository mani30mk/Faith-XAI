# 📝 FAITH-XAI — Changelog

All notable changes, bug fixes, and metric upgrades for the FAITH-XAI project are documented in this file.

---

## What Was Left Alone (Preserved Working Logic)
- **15-Feature Specification:** The 7 categorical and 8 numerical features (`FEATURE_NAMES`) remain intact as defined in the study guide.
- **Model Backbone:** The 4-layer Keras architecture (Dense 128-64-32-1 with ReLU and Sigmoid) remains the primary model.
- **SHAP Absolute Ranking:** Feature ranking for the deletion curve is strictly ordered by descending absolute SHAP attribution (`abs(shap_value)`).
- **Deletion Trapezoid Rule:** Deletion curve AUC is computed using the trapezoid rule over the fraction of features removed, with the baseline starting prediction included as point 0.
- **Decision Threshold (0.15):** Maintained as the operational default threshold across all inference, counterfactual, and UI flows.
- **Trust Score Scaling (v1):** Default `METRIC_VERSION = "v1"` retains `Faithfulness = 1 - Deletion_AUC`, `Robustness = 1 - Sensitivity`, and `Trust = mean(Faithfulness, Robustness)` with boundaries (HIGH >= 0.8, MEDIUM >= 0.6, LOW < 0.6).

---

## What Was Fixed & Added (Correctness & Hygiene `[P0]`)

### 1. Data Leakage Elimination
- Added `transform_data()` in `src/preprocessing.py` to transform test, validation, and inference inputs strictly using pre-fitted encoders/scalers without refitting.
- Split raw dataset before fitting preprocessors in `main.py`, `run_audit.py`, and `app.py`.
- Saved and loaded preprocessor objects consistently via `joblib`.

### 2. XAI Sensitivity & Perturbation Fixes
- `compute_sensitivity()` now perturbs **only numerical columns** (`NUMERICAL_COLS`), leaving categorical labels intact. Fractional Gaussian noise is no longer added to label-encoded integers.
- Explainer stochasticity eliminated by pinning `random_seed` and configuring explicit `nsamples` for KernelExplainer calls.

### 3. Centralized Configuration
- Created `src/config.py` defining `DECISION_THRESHOLD = 0.15`, `TRUST_WEIGHTS`, `TRUST_THRESHOLDS`, `CF_CONFIG`, `SHAP_CONFIG`, and centralized logger.

### 4. Flask API Hygiene & Validation
- Added strict input validation for all 15 fields with bounds checking (age in 18–100, external sources in 0–1, non-negative income/annuity/goods, positive credit), returning clean `400` error payloads on failure.
- Added dedicated `GET /health` endpoint reporting API and explainer cache readiness.
- Added dedicated `POST /explain` endpoint.
- Made `FLASK_DEBUG` configurable via environment variable (default `False`).
- Replaced console printing with structured logging (`logger.debug`, `logger.info`).
- Persisted explanation feedback submissions to `./models/feedback_log.jsonl`.

### 5. Training Quality & Imbalance
- Added automated `class_weight` calculation in `train_model()` to compensate for the ~92/8 class imbalance.
- Added `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)` callback.

### 6. Counterfactual Sanity
- Added search caps (income increase capped at +50%, loan credit decrease capped at -50%).
- Implemented dependent field co-scaling: when `AMT_CREDIT` changes, `AMT_ANNUITY` and `AMT_GOODS_PRICE` scale proportionally.

### 7. Evaluation & Verification Suite
- Created `src/evaluate.py` generating comprehensive discrimination and probability distribution reports in `reports/model_eval.json` and `reports/model_eval.md`.
- Created `audit_scratch/threshold_sweep.py` analyzing lending cost tradeoffs.
- Created `tests/` suite covering threshold consistency, deletion trapezoid rule, trust boundaries, preprocessing leakage, model shapes, counterfactuals, and API endpoints.
- Added `.github/workflows/ci.yml` for automated CI testing with `pytest`.

---

## What Was Redesigned & Reconciled (v3 Quality Overhaul & Audit)

### 1. Leakage-Free 64/16/20 Model Retraining & Cost Optimization
- Retrained model strictly on the 64% training split (`application_train.csv`, $N=196,806$), utilizing 16% validation ($N=49,202$) for early stopping and threshold tuning, and touching 20% test ($N=61,503$) once for final evaluation.
- Reconciled optimal decision threshold to $\tau^* = 0.51$ based on validation-set minimum expected cost ($10 \cdot \text{FN} + 1 \cdot \text{FP} = 27,231$).
- Reconciled test performance across thresholds:
  - $\tau^* = 0.51$: Cost = 34,295, Precision = 16.35%, Recall = 63.34% (3,145 defaults), FP = 16,095, FN = 1,820, AUC-ROC = 0.7373, PR-AUC = 0.2192.
  - $\tau = 0.50$: Cost = 34,246, Precision = 15.81%, Recall = 66.34% (3,294 defaults), FP = 17,536, FN = 1,671.
  - Legacy $\tau = 0.15$: Cost = 54,678, Precision = 8.32%, Recall = 99.44% (4,937 defaults), FP = 54,398, FN = 28.
- Documented origin of previous 9.47% precision at $\tau=0.15$ as an artifact of an earlier training run with different random split indexing.

### 2. Probability Calibration with Dual Thresholds
- Fitted Platt (sigmoid) scaling on the 16% validation split without refitting model parameters (Brier score 0.0628).
- Retained raw model score for operational decisions ($\tau^* = 0.51$) and SHAP explainer linear efficiency.
- Served calibrated probability as a display-only field with calibrated threshold $\tau_{\text{cal}} = 0.088741$, mathematically guaranteeing 100% decision agreement between raw and calibrated representations.

### 3. Faithfulness v3: Combinatorial Oracle & Non-Parametric Percentile
- Redesigned faithfulness using signed prediction drop: $\text{sign}(p_0 - \tau^*) \cdot (p_0 - p_k)$, resolving the directional deletion curve asymmetry for low-risk applicants.
- Built exhaustive combinatorial oracle evaluating all $\binom{15}{3} = 455$ subsets ($k=3$) and $\binom{15}{5} = 3003$ subsets ($k=5$).
- Declared **$k=3$ Percentile Rank $\ge 0.95$ as primary pass criterion** (ranking in the top 5% of all possible feature combinations):
  - Real SHAP pass rate: **38.0%** ($N=100$).
  - Shuffled SHAP negative control pass rate: **1.0%** (matching $\alpha=0.05$ type-I error rate).
  - Reversed SHAP negative control pass rate: **0.0%**.
  - Paired Wilcoxon signed-rank test against random orderings: $p = 3.96 \times 10^{-14}$.
- Secondary criteria established: $k=5 \ge 0.95$ (24%), joint mean $\ge 0.95$ (28%), conjunction ($k=3 \text{ and } k=5 \ge 0.95$) (19%), and unclipped combinatorial oracle ratio $\Delta_{\text{SHAP}} / \Delta_{\text{oracle}}$.

### 4. Robustness v3: Scale-Free Stability & Chance Baselines
- Restricted input perturbations strictly to continuous numerical features (8 columns: `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `YEARS_BIRTH`, `YEARS_EMPLOYED`, `EXT_SOURCE_2`, `EXT_SOURCE_3`), leaving categorical features (7 columns) untouched.
- Set headline robustness benchmark at $\sigma=0.10$ ($n_{\text{samples}}=1000$): Mean Top-3 Overlap = **0.9289** (Median = 0.9667), Mean Spearman = **0.5645**, Robustness v3 Score = **0.7467**.
- Added theoretical chance baselines: Random Top-3 Overlap $= 3/15 = \mathbf{0.2000}$, Random Spearman $= \mathbf{0.0000}$, Chance Robustness $= \mathbf{0.1000}$.
- Recomputed $\sigma=0.01$ stability from raw per-applicant arrays and reconciled the 4-decimal mean Spearman match (0.915107 vs. old cohort 0.915097): confirmed numerical coincidence with distinct underlying arrays and medians (0.9436 vs. 0.9509). Dumped raw arrays to `reports/robustness_raw_arrays.json`.

### 5. API & UI Hardening: Removal of Composite Trust Score
- Completely removed the heuristic "Composite Trust Score" and arbitrary "HIGH/MEDIUM/LOW" categorical labels from API payloads and frontend dashboard.
- Display decoupled metrics directly: Faithfulness Percentile Rank and Top-3 Stability at $\sigma=0.10$.
- Replaced global `np.random.seed` with a thread-safe explainer lock (`threading.Lock()`) and deterministic per-request RNG instances.

### 6. Performance Benchmarking & Test Suite Optimization
- Empirically benchmarked production endpoint latencies:
  - Fast inference (`POST /predict`): Mean **89.6 ms**, Median **87.3 ms** ($N=50$).
  - Full explanation (`POST /explain`): Mean **2,489.4 ms** (~2.49 s, $N=10$).
- Tagged 100-applicant cohort and oracle verification tests with `@pytest.mark.slow`.
- Added clean skip logic in `tests/test_negative_controls.py` so that fresh checkouts without pre-cached reports skip cleanly and fast CI runs in under 1 second.

---

## Release v3.0 (Final Verification & Hardening)

### 1. Robustness Cohort Disjointness Verified
- Compared pre-retrained robustness cohort (`reports/validity_checks.json`) against retrained robustness cohort (`reports/robustness_raw_arrays.json`): confirmed **0 / 30 (0.0%) shared indices**.
- Confirmed the 4-decimal match in mean Spearman (0.9151) is a numerical coincidence across completely disjoint applicant samples with distinct medians (0.9436 vs. 0.9509).

### 2. Serving Explainer Alignment & Parameter Disclosure
- Aligned background sampling in `app.py` to sample strictly from the clean 64% training split with pinned `random_state=42`.
- Explicitly documented the serving profile (`nsamples=200`, `runs=3, nsamples=100` at $\sigma=0.10$) vs. offline audit profile (`nsamples=1000`, `runs=10, nsamples=1000` across 5 sigmas) in `README.md`.

### 3. Explainer Determinism & Multi-Applicant Testing
- Verified 100% reproducibility of `/explain` across 5 distinct borrower profiles (identical top features, faithfulness percentiles, and stability scores).
- Added dedicated `test_explainer_multi_applicant_reproducibility` test to `tests/test_api.py` marked `@pytest.mark.slow`.

### 4. UI Copy Refinement & Governance Transparency
- Reworded the UI faithfulness badge from `"Top 5% (Pass)"` to `"In top 5% of feature sets"` in `static/js/main.js`.
- Added comprehensive "Known Limitations" section in `README.md` covering off-distribution mean replacement, single-dataset scope, finite cohort sizes, lack of formal fairness audit, `CODE_GENDER` feature presence, proxy explanation metrics, and process-level lock serialization.
- Documented the benchmark host hardware (Windows 11, Intel Core i5-12500H, 8 GB RAM).

---

## Release v3.0.1 (Serve-Profile Validation & Dual-Mode Serving)

### 1. Empirical Serve-Profile Validation Across Cohorts
- Ran the exact served configuration (`nsamples = 200` for SHAP; 3 runs at $\sigma = 0.10$ with `nsamples = 100`, `random_seed = 42`) across the identical 100-applicant faithfulness cohort and 30-applicant robustness cohort:
  - **$k=3$ Percentile $\ge 0.95$ Pass Rate:** **38.0%** (38/100) — *Exact parity with the 1,000-sample audit profile (38.0%)*.
  - **Mean Faithfulness Percentile:** **0.7906** (Median: 0.8967) vs. audit profile 0.7784.
  - **Robustness at $\sigma=0.10$ (Top-3 Overlap):** Mean = **0.9000** (Median: 0.8889) vs. audit profile 0.9289.
  - **Robustness at $\sigma=0.10$ (Spearman Rank):** Mean = **0.5287** (Median: 0.5613) vs. audit profile 0.5645.
  - **Robustness v3 Combined Score:** **0.7151** vs. audit profile 0.7467.
  - **Served vs. Audit SHAP Correlation:** Mean Spearman rank correlation = **0.8339** across all 100 applicants, demonstrating high preservation of key feature attributions under a $5\times$ compute reduction.
  - Persisted validation dataset and comparisons to `reports/served_profile_validation.json`.

### 2. UI Transparency & Quick Estimate Badging
- Labeled explanation quality metrics in `templates/index.html` with explicit **"Quick Estimate"** badges.
- Updated metric subtexts to disclose that interactive dashboard values represent quick serving estimates ($n_{\text{samples}}=200$, 3 perturbation runs) rather than exhaustive offline audits.

### 3. Dual-Mode Serving: Interactive vs. Audit Endpoint
- Implemented `mode` query parameter and payload support (`?mode=served` vs. `?mode=audit`) in `POST /explain` and `POST /predict` in `app.py`:
  - `mode=served` (default): Fast operational serving with `nsamples=200`, 3 runs at $\sigma=0.10$ with `nsamples=100`. Mean latency = **2.400 s**.
  - `mode=audit`: Deep offline audit mode on demand with `nsamples=1000`, 10 runs at $\sigma=0.10$ with `nsamples=1000`. Measured latency = **29.135 s**.
- Persisted benchmark metrics to `reports/mode_latency_benchmark.json`.

### 4. Test Suite & Documentation
- Added `test_explain_modes` and `@pytest.mark.slow` `test_explain_mode_audit` to `tests/test_api.py`.
- Updated `README.md` with dedicated "Served vs. Audit Profile" section detailing side-by-side empirical metrics, rank correlations, and latency trade-offs.
- All 32 automated tests verified passing.

