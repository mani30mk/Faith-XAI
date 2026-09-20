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
