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
    preprocess_data, get_target_and_features, transform_data, load_preprocessors,
    FEATURE_NAMES, NUMERICAL_COLS, CATEGORICAL_COLS, preprocess_input
)
from src.data_loader import load_data
from src.xai_engine import (
    deletion_curve, insertion_curve, compute_sensitivity,
    compute_trust_score, generate_counterfactuals
)
from src.report import generate_text_explanation, generate_audit_report

app = Flask(__name__)

# Global variables for model and preprocessors
model = None
scaler = None
label_encoders = None
imputer_num = None
imputer_cat = None
explainer = None
background_mean = None

def initialize():
    """Load model, preprocessors, and setup SHAP explainer without data leakage"""
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean
    
    MODEL_PATH = "./models/black_box_loan_model.keras"
    PREPROCESSORS_PATH = "./models"
    
    print("🔄 Loading model and preprocessors...")
    
    # Load preprocessors using clean loader
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREPROCESSORS_PATH)
    
    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Setup SHAP explainer
    print("🔄 Setting up SHAP explainer...")
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)
    
    from sklearn.model_selection import train_test_split
    X_train_raw, _, _, _ = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)
    
    # Transform using saved preprocessors (NO refit to avoid leakage/mismatch)
    X_train = transform_data(X_train_raw, imputer_num, imputer_cat, label_encoders, scaler)
    
    X_train_np = X_train.values
    background = shap.sample(X_train_np, 100)
    background_mean = np.mean(X_train_np, axis=0)
    
    def model_predict(x):
        return model.predict(x, verbose=0).reshape(-1)
    
    explainer = shap.KernelExplainer(model_predict, background)
    
    print("✅ Ready to serve predictions!")

def parse_and_validate_input(data):
    """Parses and bounds user inputs to prevent crashes and out-of-distribution extremes."""
    if not isinstance(data, dict):
        raise ValueError("Invalid request body. Expected JSON object.")
        
    return {
        "NAME_CONTRACT_TYPE": str(data.get("contract_type", "Cash loans")),
        "CODE_GENDER": str(data.get("gender", "M")),
        "FLAG_OWN_CAR": str(data.get("own_car", "N")),
        "FLAG_OWN_REALTY": str(data.get("own_realty", "N")),
        "NAME_EDUCATION_TYPE": str(data.get("education", "Secondary / secondary special")),
        "NAME_INCOME_TYPE": str(data.get("income_type", "Working")),
        "NAME_FAMILY_STATUS": str(data.get("family_status", "Single / not married")),
        "AMT_INCOME_TOTAL": max(float(data.get("income", 100000)), 0.0),
        "AMT_CREDIT": max(float(data.get("credit", 500000)), 1000.0),
        "AMT_ANNUITY": max(float(data.get("annuity", 25000)), 0.0),
        "AMT_GOODS_PRICE": max(float(data.get("goods_price", 450000)), 0.0),
        "DAYS_BIRTH": -int(max(min(float(data.get("age", 30)), 100.0), 18.0) * 365),
        "DAYS_EMPLOYED": -int(max(float(data.get("years_employed", 5)), 0.0) * 365),
        "EXT_SOURCE_2": max(min(float(data.get("ext_source_2", 0.5)), 1.0), 0.0),
        "EXT_SOURCE_3": max(min(float(data.get("ext_source_3", 0.5)), 1.0), 0.0)
    }

def run_explanation_pipeline(user_input, x, prob, decision, threshold=0.15):
    """Runs SHAP, deletion AUC, sensitivity, and counterfactuals."""
    import pandas as pd
    shap_vals = explainer.shap_values(x, nsamples=200)[0]
    if len(shap_vals.shape) > 1:
        shap_vals = shap_vals[0]
    
    explanation_df = pd.DataFrame({"feature": FEATURE_NAMES, "shap_value": shap_vals})
    explanation_df["abs"] = explanation_df["shap_value"].abs()
    explanation_df = explanation_df.sort_values("abs", ascending=False)
    
    # AUC metrics
    ranked = explanation_df["feature"].tolist()
    del_scores = deletion_curve(model, x.copy(), ranked, background_mean)
    del_scores = [prob] + del_scores
    auc_del = np.trapz(del_scores, np.linspace(0, 1, len(del_scores)))
    
    # Sensitivity
    sensitivity = compute_sensitivity(model, explainer, x, nsamples=200)
    
    # Trust score
    trust = compute_trust_score(auc_del, sensitivity)
    
    # Counterfactuals
    counterfactuals = None
    if decision == "High Risk":
        counterfactuals = generate_counterfactuals(
            user_input, model, scaler, label_encoders,
            imputer_num, imputer_cat, threshold=threshold
        )
    
    top_features = []
    for _, row in explanation_df.head(5).iterrows():
        top_features.append({
            "feature": row["feature"],
            "impact": round(float(row["abs"]), 4),
            "direction": "increases" if row["shap_value"] > 0 else "decreases"
        })
        
    return {
        "top_features": top_features,
        "trust_score": round(trust["trust_score"], 2),
        "trust_label": trust["trust_label"],
        "faithfulness": round(trust["faithfulness_score"], 2),
        "robustness": round(trust["robustness_score"], 2),
        "counterfactuals": counterfactuals if counterfactuals else [],
        "text_explanation": generate_text_explanation(explanation_df)
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Fast prediction endpoint.
    If include_explanation is True (default for backward compatibility),
    also generates the full XAI report.
    """
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean
    
    try:
        data = request.json or {}
        user_input = parse_and_validate_input(data)
        
        # Preprocess
        x = preprocess_input(user_input, scaler, label_encoders, imputer_num, imputer_cat)
        
        # Predict
        prob = float(model.predict(x, verbose=0)[0][0])
        threshold = 0.15
        decision = "High Risk" if prob >= threshold else "Low Risk"
        
        response = {
            "success": True,
            "decision": decision,
            "probability": round(prob * 100, 2),
            "threshold": threshold
        }
        
        # Check if full explanation requested (default True for compatibility)
        include_explanation = data.get("include_explanation", True)
        if include_explanation and explainer is not None:
            exp_results = run_explanation_pipeline(user_input, x, prob, decision, threshold)
            response.update(exp_results)
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/explain', methods=['POST'])
def explain():
    """
    Dedicated endpoint for comprehensive XAI audit:
    SHAP explanations, deletion faithfulness, robustness sensitivity, and counterfactuals.
    """
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean
    
    try:
        data = request.json or {}
        user_input = parse_and_validate_input(data)
        
        x = preprocess_input(user_input, scaler, label_encoders, imputer_num, imputer_cat)
        prob = float(model.predict(x, verbose=0)[0][0])
        threshold = 0.15
        decision = "High Risk" if prob >= threshold else "Low Risk"
        
        exp_results = run_explanation_pipeline(user_input, x, prob, decision, threshold)
        
        result = {
            "success": True,
            "decision": decision,
            "probability": round(prob * 100, 2),
            **exp_results
        }
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/feedback', methods=['POST'])
def feedback():
    """Handle user feedback submission for explanation quality and persist to file"""
    try:
        data = request.json or {}
        trust = float(data.get('trust', 0))
        understanding = float(data.get('understanding', 0))
        actionability = float(data.get('actionability', 0))
        
        avg_score = (trust + understanding + actionability) / 3
        
        feedback_entry = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "trust": trust,
            "understanding": understanding,
            "actionability": actionability,
            "quality_score": round(avg_score, 2)
        }
        
        # Persist feedback log
        os.makedirs("./models", exist_ok=True)
        with open("./models/feedback_log.jsonl", "a") as f:
            f.write(json.dumps(feedback_entry) + "\n")
        
        print(f"\n--- USER FEEDBACK SAVED ---")
        print(f"Trust: {trust}/5 | Understanding: {understanding}/5 | Actionability: {actionability}/5")
        print(f"Average Explanation Quality Score: {avg_score:.2f}/5.0")
        print(f"---------------------------\n")
        
        return jsonify({"success": True, "quality_score": round(avg_score, 2)})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == '__main__':
    initialize()
    app.run(debug=False, host='0.0.0.0', port=5000)

