"""
Flask Web Application for FAITH-XAI Loan Risk Prediction
"""
import os
import sys
import json
import datetime
import joblib
import numpy as np
import shap
import tensorflow as tf
from flask import Flask, render_template, request, jsonify

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.preprocessing import (
    load_preprocessors, FEATURE_NAMES, NUMERICAL_COLS, CATEGORICAL_COLS, preprocess_input
)
import threading
from src.xai_engine import (
    deletion_curve, insertion_curve, compute_sensitivity,
    compute_trust_score, generate_counterfactuals,
    compute_robustness_v2, compute_faithfulness_v3, compute_robustness_v3
)
from src.report import generate_text_explanation, generate_audit_report
from src.config import (
    DECISION_THRESHOLD, SCORE_THRESHOLD, CALIBRATED_THRESHOLD,
    SHAP_CONFIG, CF_CONFIG, METRIC_VERSION, logger
)

app = Flask(__name__)
explainer_lock = threading.Lock()

# Global variables for model and preprocessors
model = None
scaler = None
label_encoders = None
imputer_num = None
imputer_cat = None
explainer = None
background_mean = None
calibrator_platt = None

def calibrate_probability(raw_score):
    """
    Calibrates a raw model risk score to default probability percentage using Platt scaling.
    Returns float percentage rounded to 2 decimal places (e.g. 8.87 for 8.87%).
    """
    global calibrator_platt
    if calibrator_platt is not None:
        cal = float(calibrator_platt.predict_proba(np.array([[raw_score]]))[:, 1][0])
    else:
        cal = raw_score
    return round(cal * 100, 2)

def initialize():
    """Load model, preprocessors, and setup SHAP explainer from precomputed background without data leakage"""
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean, calibrator_platt
    if model is not None and explainer is not None:
        return
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "black_box_loan_model.keras")
    PREPROCESSORS_PATH = os.path.join(BASE_DIR, "models")
    ARTIFACTS_PATH = os.path.join(BASE_DIR, "artifacts")
    
    logger.info("Loading model and preprocessors...")
    
    # Load preprocessors using clean loader
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREPROCESSORS_PATH)
    
    # Load Platt calibrator
    platt_path = os.path.join(PREPROCESSORS_PATH, "calibrator_platt.joblib")
    if os.path.exists(platt_path):
        calibrator_platt = joblib.load(platt_path)
        logger.info("Loaded Platt calibrator successfully.")
    else:
        calibrator_platt = None
    
    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Setup SHAP explainer from precomputed 100-row background
    logger.info("Loading SHAP background...")
    bg_path = os.path.join(ARTIFACTS_PATH, "background_100.npy")
    mean_path = os.path.join(ARTIFACTS_PATH, "background_mean.npy")
    
    if os.path.exists(bg_path):
        background = np.load(bg_path).astype(np.float32)
    else:
        raise FileNotFoundError(f"Missing required background matrix at {bg_path}")
        
    if os.path.exists(mean_path):
        background_mean = np.load(mean_path).astype(np.float32)
    else:
        background_mean = np.mean(background, axis=0).astype(np.float32)
    
    def model_predict(x):
        return model.predict(x, verbose=0).reshape(-1)
    
    explainer = shap.KernelExplainer(model_predict, background)
    
    logger.info("Ready to serve predictions!")

# Initialize at import time so gunicorn app:app works immediately
initialize()

def parse_and_validate_input(data):
    """
    Parses and strictly validates user inputs.
    Returns sanitized dictionary or raises ValueError with descriptive message.
    """
    if not isinstance(data, dict):
        raise ValueError("Invalid request body: JSON object required.")
        
    required_num_fields = ["income", "credit", "annuity", "goods_price", "age", "years_employed", "ext_source_2", "ext_source_3"]
    parsed_nums = {}
    
    for f in required_num_fields:
        val = data.get(f)
        if val is None or str(val).strip() == "":
            raise ValueError(f"Missing required field: '{f}'.")
        try:
            parsed_nums[f] = float(val)
        except (ValueError, TypeError):
            raise ValueError(f"Field '{f}' must be a valid number, got '{val}'.")

    # Range checks
    if parsed_nums["income"] < 0:
        raise ValueError("Field 'income' cannot be negative.")
    if parsed_nums["credit"] <= 0:
        raise ValueError("Field 'credit' must be greater than zero.")
    if parsed_nums["annuity"] < 0:
        raise ValueError("Field 'annuity' cannot be negative.")
    if parsed_nums["goods_price"] < 0:
        raise ValueError("Field 'goods_price' cannot be negative.")
    if not (18 <= parsed_nums["age"] <= 100):
        raise ValueError(f"Field 'age' must be between 18 and 100, got {parsed_nums['age']}.")
    if parsed_nums["years_employed"] < 0:
        raise ValueError("Field 'years_employed' cannot be negative.")
    if not (0.0 <= parsed_nums["ext_source_2"] <= 1.0):
        raise ValueError(f"Field 'ext_source_2' must be between 0.0 and 1.0, got {parsed_nums['ext_source_2']}.")
    if not (0.0 <= parsed_nums["ext_source_3"] <= 1.0):
        raise ValueError(f"Field 'ext_source_3' must be between 0.0 and 1.0, got {parsed_nums['ext_source_3']}.")

    return {
        "NAME_CONTRACT_TYPE": str(data.get("contract_type", "Cash loans")),
        "CODE_GENDER": str(data.get("gender", "M")),
        "FLAG_OWN_CAR": str(data.get("own_car", "N")),
        "FLAG_OWN_REALTY": str(data.get("own_realty", "N")),
        "NAME_EDUCATION_TYPE": str(data.get("education", "Secondary / secondary special")),
        "NAME_INCOME_TYPE": str(data.get("income_type", "Working")),
        "NAME_FAMILY_STATUS": str(data.get("family_status", "Single / not married")),
        "AMT_INCOME_TOTAL": parsed_nums["income"],
        "AMT_CREDIT": parsed_nums["credit"],
        "AMT_ANNUITY": parsed_nums["annuity"],
        "AMT_GOODS_PRICE": parsed_nums["goods_price"],
        "DAYS_BIRTH": -int(parsed_nums["age"] * 365),
        "DAYS_EMPLOYED": -int(parsed_nums["years_employed"] * 365),
        "EXT_SOURCE_2": parsed_nums["ext_source_2"],
        "EXT_SOURCE_3": parsed_nums["ext_source_3"]
    }

def run_explanation_pipeline(user_input, x, prob, decision, threshold=DECISION_THRESHOLD, mode="served"):
    """
    Runs SHAP, k=3 faithfulness percentile, and top-3 stability at sigma=0.10 under thread lock.
    Modes:
      - 'served': nsamples=200 for SHAP, runs=3 at sigma=0.10 with nsamples=100 (fast ~2s quick estimate)
      - 'audit':  nsamples=1000 for SHAP, runs=10 at sigma=0.10 with nsamples=1000 (deep research audit)
    """
    import pandas as pd
    
    is_audit = (str(mode).lower() == "audit")
    shap_nsamples = 1000 if is_audit else SHAP_CONFIG.get("nsamples", 200)
    rob_runs = 10 if is_audit else 3
    rob_nsamples = 1000 if is_audit else 100
    
    # Thread-safe seeded explanation and perturbation evaluation
    with explainer_lock:
        np.random.seed(SHAP_CONFIG.get("random_seed", 42))
        shap_vals = explainer.shap_values(x, nsamples=shap_nsamples, silent=True)[0]
        if len(shap_vals.shape) > 1:
            shap_vals = shap_vals[0]
        
        # Headline perturbation stability at sigma=0.10
        rob_res = compute_robustness_v3(
            model, explainer, x, sigma=0.10, runs=rob_runs, nsamples=rob_nsamples, random_seed=42
        )
    
    explanation_df = pd.DataFrame({"feature": FEATURE_NAMES, "shap_value": shap_vals})
    explanation_df["abs"] = explanation_df["shap_value"].abs()
    explanation_df = explanation_df.sort_values("abs", ascending=False)
    
    # Primary Faithfulness: k=3 percentile rank among all 455 subsets on signed drop
    faith_v3 = compute_faithfulness_v3(
        model, x, shap_vals, background_mean, k_list=[3], threshold=threshold
    )
    faithfulness_pct = float(faith_v3["k_3"]["percentile_rank"])
    top3_stability = float(rob_res["mean_overlap"])
    
    # Counterfactuals
    counterfactuals = None
    if decision == "High Risk":
        counterfactuals = generate_counterfactuals(
            user_input, model, scaler, label_encoders,
            imputer_num, imputer_cat, threshold=threshold
        )
    
    # Feature Deletion Trajectory (SHAP-ordered progressive ablation)
    ordered_features = explanation_df["feature"].tolist()
    ordered_indices = [FEATURE_NAMES.index(f) for f in ordered_features]
    
    X_del = np.repeat(x, 16, axis=0)
    for step_i, feat_idx in enumerate(ordered_indices, start=1):
        X_del[step_i:, feat_idx] = background_mean[feat_idx]
    del_scores = model.predict(X_del, verbose=0).reshape(-1)
    auc_deletion = float(np.trapz(del_scores, np.linspace(0, 1, 16)))

    # Random Baseline Deletion Trajectory (deterministic seed for reproducibility)
    rng = np.random.RandomState(42)
    rand_indices = rng.permutation(len(FEATURE_NAMES))
    X_rand = np.repeat(x, 16, axis=0)
    for step_i, feat_idx in enumerate(rand_indices, start=1):
        X_rand[step_i:, feat_idx] = background_mean[feat_idx]
    rand_scores = model.predict(X_rand, verbose=0).reshape(-1)
    auc_random = float(np.trapz(rand_scores, np.linspace(0, 1, 16)))

    top_features = []
    for _, row in explanation_df.head(5).iterrows():
        top_features.append({
            "feature": row["feature"],
            "impact": round(float(row["abs"]), 4),
            "direction": "increases" if row["shap_value"] > 0 else "decreases"
        })
        
    return {
        "mode": "audit" if is_audit else "served",
        "top_features": top_features,
        "faithfulness_percentile": round(faithfulness_pct, 4),
        "top3_stability_sigma_010": round(top3_stability, 4),
        "faithfulness": round(faithfulness_pct, 4),
        "robustness": round(top3_stability, 4),
        "deletion_curve": [round(float(s), 4) for s in del_scores],
        "random_deletion_curve": [round(float(s), 4) for s in rand_scores],
        "auc_deletion": round(auc_deletion, 4),
        "auc_random": round(auc_random, 4),
        "deletion_features_ordered": ordered_features,
        "counterfactuals": counterfactuals if counterfactuals else [],
        "counterfactual_ranges": CF_CONFIG,
        "text_explanation": generate_text_explanation(explanation_df, user_input=user_input)
    }

@app.route('/')
def index():
    feedback_enabled = os.getenv("FEEDBACK_ENABLED", "true").lower() in ("1", "true", "yes")
    return render_template('index.html', feedback_enabled=feedback_enabled)

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint confirming API, model, and explainer status."""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "explainer_cached": explainer is not None,
        "decision_threshold": DECISION_THRESHOLD
    }), 200

@app.route('/predict', methods=['POST'])
def predict():
    """
    Fast prediction endpoint.
    If include_explanation is True (default for backward compatibility),
    also generates the full XAI report.
    Supports mode query parameter or json field: ?mode=audit or ?mode=served (default).
    """
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean
    
    try:
        data = request.json or {}
        user_input = parse_and_validate_input(data)
        mode = request.args.get("mode", data.get("mode", "served"))
        audit_mode_enabled = os.getenv("AUDIT_MODE_ENABLED", "true").lower() in ("1", "true", "yes")
        if not audit_mode_enabled and str(mode).lower() == "audit":
            mode = "served"
        
        # Preprocess
        x = preprocess_input(user_input, scaler, label_encoders, imputer_num, imputer_cat)
        
        # Predict
        prob = float(model.predict(x, verbose=0)[0][0])
        decision = "High Risk" if prob >= DECISION_THRESHOLD else "Low Risk"
        
        cal_prob_pct = calibrate_probability(prob)
        
        response = {
            "success": True,
            "decision": decision,
            "risk_score": round(prob, 4),
            "probability": round(prob * 100, 2),
            "calibrated_default_probability_pct": cal_prob_pct,
            "threshold": DECISION_THRESHOLD,
            "calibrated_threshold": CALIBRATED_THRESHOLD,
            "calibrated_threshold_pct": round(CALIBRATED_THRESHOLD * 100, 2),
            "counterfactual_ranges": CF_CONFIG
        }
        
        # Check if full explanation requested (default True for compatibility)
        include_explanation = data.get("include_explanation", True)
        if include_explanation and explainer is not None:
            exp_results = run_explanation_pipeline(user_input, x, prob, decision, DECISION_THRESHOLD, mode=mode)
            response.update(exp_results)
        
        return jsonify(response)
        
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        logger.exception("Unexpected error in /predict")
        return jsonify({"success": False, "error": "Internal server error occurred."}), 500

@app.route('/explain', methods=['POST'])
def explain():
    """
    Dedicated endpoint for comprehensive XAI audit:
    SHAP explanations, deletion faithfulness, robustness sensitivity, and counterfactuals.
    Supports mode query parameter or json field: ?mode=audit (nsamples=1000, 10 runs) or ?mode=served (nsamples=200, 3 runs).
    """
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean
    
    try:
        data = request.json or {}
        user_input = parse_and_validate_input(data)
        mode = request.args.get("mode", data.get("mode", "served"))
        audit_mode_enabled = os.getenv("AUDIT_MODE_ENABLED", "true").lower() in ("1", "true", "yes")
        if not audit_mode_enabled and str(mode).lower() == "audit":
            mode = "served"
        
        x = preprocess_input(user_input, scaler, label_encoders, imputer_num, imputer_cat)
        prob = float(model.predict(x, verbose=0)[0][0])
        decision = "High Risk" if prob >= DECISION_THRESHOLD else "Low Risk"
        
        cal_prob_pct = calibrate_probability(prob)
        
        exp_results = run_explanation_pipeline(user_input, x, prob, decision, DECISION_THRESHOLD, mode=mode)
        
        result = {
            "success": True,
            "decision": decision,
            "risk_score": round(prob, 4),
            "probability": round(prob * 100, 2),
            "calibrated_default_probability_pct": cal_prob_pct,
            "threshold": DECISION_THRESHOLD,
            "calibrated_threshold": CALIBRATED_THRESHOLD,
            "calibrated_threshold_pct": round(CALIBRATED_THRESHOLD * 100, 2),
            "counterfactual_ranges": CF_CONFIG,
            **exp_results
        }
        return jsonify(result)
        
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        logger.exception("Unexpected error in /explain")
        return jsonify({"success": False, "error": "Internal server error occurred."}), 500

@app.route('/feedback', methods=['POST'])
def feedback():
    """Handle user feedback submission for explanation quality and persist to file"""
    feedback_enabled = os.getenv("FEEDBACK_ENABLED", "true").lower() in ("1", "true", "yes")
    if not feedback_enabled:
        return jsonify({"success": False, "error": "Feedback collection is disabled in this environment."}), 403
        
    try:
        data = request.json or {}
        confidence = float(data.get('confidence', data.get('trust', 0)))
        understanding = float(data.get('understanding', 0))
        actionability = float(data.get('actionability', 0))
        
        avg_score = (confidence + understanding + actionability) / 3
        
        feedback_entry = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "confidence": confidence,
            "understanding": understanding,
            "actionability": actionability,
            "quality_score": round(avg_score, 2)
        }
        
        # Persist feedback log
        os.makedirs("./models", exist_ok=True)
        with open("./models/feedback_log.jsonl", "a") as f:
            f.write(json.dumps(feedback_entry) + "\n")
        
        logger.info(f"User feedback saved: Confidence={confidence}, Understanding={understanding}, Actionability={actionability} (Avg={avg_score:.2f})")
        
        return jsonify({"success": True, "quality_score": round(avg_score, 2)})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == '__main__':
    debug_mode = os.getenv("FLASK_DEBUG", "0").lower() in ("1", "true")
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    app.run(debug=debug_mode, host=host, port=port)


