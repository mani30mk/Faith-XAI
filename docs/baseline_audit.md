# Baseline Audit Report: Faith-XAI

Audit timestamp: 2026-09-20
Git branch: `audit-upgrade`
Status: Baseline safety net established (models and preprocessors archived in `artifacts/baseline/`).

---

## 1. Study Guide Verification Table

| # | Guide claim | Status | Evidence |
|---|-------------|--------|----------|
| 1 | 15 features (7 categorical, 8 numeric) | **EXISTS** | [`src/preprocessing.py:18-28`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/preprocessing.py#L18-L28): `CATEGORICAL_COLS` has 7, `NUMERICAL_COLS` has 8, `FEATURE_NAMES` has 15 features total. |
| 2 | Dense 128-64-32-1, Adam, BCE, 20 epochs, batch 64, validation_split 0.2 | **DIFFERS** | [`src/model.py:8-16`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/model.py#L8-L16): Dense layers match, but includes `BatchNormalization` and `Dropout(0.3)`. [`src/model.py:38`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/model.py#L38): `validation_split=0.1` (not 0.2). |
| 3 | Threshold 0.15 used everywhere (eval, inference, counterfactual, app, report) | **EXISTS** | Used consistently: [`src/inference.py:20`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/inference.py#L20), [`src/xai_engine.py:76`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/xai_engine.py#L76), [`app.py:102`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/app.py#L102), [`run_audit.py:103`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/run_audit.py#L103). To be unified in `src/config.py`. |
| 4 | Imputers/encoders/scaler fit on train only, saved with joblib, reused at inference | **EXISTS** | [`src/preprocessing.py:56-88`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/preprocessing.py#L56-L88): Fitted on train only, saved via `joblib.dump`, and `transform_data()` used for test/inference without refitting. |
| 5 | Unseen category -> `ValueError` catch, warning log, fallback to most frequent | **EXISTS** | [`src/preprocessing.py:107-124`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/preprocessing.py#L107-L124): Emits `warnings.warn` and falls back to mode class (`imputer_cat.statistics_`). |
| 6 | KernelExplainer, 100 background rows | **EXISTS** | [`app.py:65`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/app.py#L65), [`main.py:73`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/main.py#L73), [`run_audit.py:128`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/run_audit.py#L128): `shap.sample(X_train_np, 100)`. |
| 7 | Explainer built once and cached (not per request) | **EXISTS** | [`app.py:72`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/app.py#L72): Instantiated in `initialize()` and stored in global `explainer`. |
| 8 | `feature_order` built by absolute or signed SHAP (which?) | **EXISTS** | Absolute SHAP: [`src/inference.py:37`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/inference.py#L37), [`app.py:90`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/app.py#L90) sorts by `explanation_df["shap_value"].abs()` descending. |
| 9 | Deletion AUC method (trapezoid / sum / mean) and whether start point included | **EXISTS** | Trapezoid rule with start point included: [`src/inference.py:46-47`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/inference.py#L46-L47) uses `del_scores = [initial_score] + del_scores` and `np.trapz(del_scores, np.linspace(0, 1, len(del_scores)))`. |
| 10 | `/predict` and `/explain` return what the guide says | **EXISTS** | [`app.py:117-156`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/app.py#L117-L156): Both `POST /predict` (fast inference + optional explanation) and `POST /explain` (full XAI audit) endpoints exist. |
| 11 | Input validation in Flask | **DIFFERS** | Basic bounds clamping exists in [`app.py:71-88`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/app.py#L71-L88); requires strict 400 error payload on invalid/missing fields per Phase 2.6. |
| 12 | Logging instead of `print`; `verbose=0` on `model.predict` | **DIFFERS** | `verbose=0` implemented on all `model.predict` calls, but console `print()` remains across `src/xai_engine.py`, `src/inference.py`, `src/report.py`. Needs `logging.getLogger(__name__)`. |
| 13 | Class-imbalance handling | **EXISTS** | [`src/model.py:25-39`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/model.py#L25-L39): Dynamic `class_weight` computed from `y_train` distribution and passed to `model.fit()`. |
| 14 | Dropout / early stopping | **DIFFERS** | `Dropout(0.3)` exists at [`src/model.py:13`](file:///c:/Users/manio/Documents/projects/previous%20projects/Faith-XAI/src/model.py#L13); `EarlyStopping` callback is currently missing. |
| 15 | Automated tests | **DIFFERS** | Integration test script exists in `audit_scratch/test_pipeline.py`, but formal `tests/` directory with `pytest` unit suites and CI workflow is missing. |
| 16 | Model evaluation report (AUC-ROC, precision, recall, confusion matrix) | **MISSING** | No `src/evaluate.py` or `reports/model_eval.json`/`.md` exists yet. |
