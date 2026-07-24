"""
Flask Web Application for FAITH-XAI Loan Risk Prediction
"""
import os
import sys
import joblib
import numpy as np
import shap
import tensorflow as tf
from flask import Flask, render_template, request, jsonify

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.preprocessing import (
    preprocess_data, get_target_and_features, fit_preprocessors,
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
    """Load model, preprocessors, and setup SHAP explainer"""
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean
    
    MODEL_PATH = "./models/black_box_loan_model.keras"
    PREPROCESSORS_PATH = "./models"
    
    print("🔄 Loading model and preprocessors...")
    
    # Load preprocessors
    scaler = joblib.load(os.path.join(PREPROCESSORS_PATH, "scaler.pkl"))
    label_encoders = joblib.load(os.path.join(PREPROCESSORS_PATH, "label_encoders.pkl"))
    imputer_num = joblib.load(os.path.join(PREPROCESSORS_PATH, "imputer_num.pkl"))
    imputer_cat = joblib.load(os.path.join(PREPROCESSORS_PATH, "imputer_cat.pkl"))
    
    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Setup SHAP explainer
    print("🔄 Setting up SHAP explainer...")
    df = load_data()
    df = preprocess_data(df)
    X_raw, y = get_target_and_features(df)
    X, _, _, _, _ = fit_preprocessors(X_raw.copy())
    
    from sklearn.model_selection import train_test_split
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    X_train_np = X_train.values
    background = shap.sample(X_train_np, 100)
    background_mean = np.mean(X_train_np, axis=0)
    
    def model_predict(x):
        return model.predict(x, verbose=0).reshape(-1)
    
    explainer = shap.KernelExplainer(model_predict, background)
    
    print("✅ Ready to serve predictions!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model, scaler, label_encoders, imputer_num, imputer_cat, explainer, background_mean
    
    try:
        data = request.json
        
        # Build user input dict
        user_input = {
            "NAME_CONTRACT_TYPE": data.get("contract_type", "Cash loans"),
            "CODE_GENDER": data.get("gender", "M"),
            "FLAG_OWN_CAR": data.get("own_car", "N"),
            "FLAG_OWN_REALTY": data.get("own_realty", "N"),
            "NAME_EDUCATION_TYPE": data.get("education", "Secondary / secondary special"),
            "NAME_INCOME_TYPE": data.get("income_type", "Working"),
            "NAME_FAMILY_STATUS": data.get("family_status", "Single / not married"),
            "AMT_INCOME_TOTAL": float(data.get("income", 100000)),
            "AMT_CREDIT": float(data.get("credit", 500000)),
            "AMT_ANNUITY": float(data.get("annuity", 25000)),
            "AMT_GOODS_PRICE": float(data.get("goods_price", 450000)),
            "DAYS_BIRTH": -int(float(data.get("age", 30)) * 365),
            "DAYS_EMPLOYED": -int(float(data.get("years_employed", 5)) * 365),
            "EXT_SOURCE_2": float(data.get("ext_source_2", 0.5)),
            "EXT_SOURCE_3": float(data.get("ext_source_3", 0.5))
        }
        
        # Preprocess
        x = preprocess_input(user_input, scaler, label_encoders, imputer_num, imputer_cat)
        
        # Predict
        prob = float(model.predict(x, verbose=0)[0][0])
        threshold = 0.15
        decision = "High Risk" if prob >= threshold else "Low Risk"
        
        # SHAP explanation
        import pandas as pd
        shap_vals = explainer.shap_values(x)[0]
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
        sensitivity = compute_sensitivity(model, explainer, x)
        
        # Trust score
        trust = compute_trust_score(auc_del, sensitivity)
        
        # Counterfactuals
        counterfactuals = None
        if decision == "High Risk":
            counterfactuals = generate_counterfactuals(
                user_input, model, scaler, label_encoders,
                imputer_num, imputer_cat, threshold=threshold
            )
        
        # Build response
        top_features = []
        for _, row in explanation_df.head(5).iterrows():
            top_features.append({
                "feature": row["feature"],
                "impact": round(row["abs"], 4),
                "direction": "increases" if row["shap_value"] > 0 else "decreases"
            })
        
        result = {
            "success": True,
            "decision": decision,
            "probability": round(prob * 100, 2),
            "top_features": top_features,
            "trust_score": round(trust["trust_score"], 2),
            "trust_label": trust["trust_label"],
            "faithfulness": round(trust["faithfulness_score"], 2),
            "robustness": round(trust["robustness_score"], 2),
            "counterfactuals": counterfactuals if counterfactuals else [],
            "text_explanation": generate_text_explanation(explanation_df)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/feedback', methods=['POST'])
def feedback():
    """Handle user feedback submission for explanation quality"""
    try:
        data = request.json
        trust = data.get('trust', 0)
        understanding = data.get('understanding', 0)
        actionability = data.get('actionability', 0)
        
        avg_score = (trust + understanding + actionability) / 3
        
        print(f"\n--- USER FEEDBACK RECEIVED ---")
        print(f"Trust: {trust}/5 | Understanding: {understanding}/5 | Actionability: {actionability}/5")
        print(f"Average Explanation Quality Score: {avg_score:.2f}/5.0")
        print(f"------------------------------\n")
        
        return jsonify({"success": True, "quality_score": avg_score})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == '__main__':
    initialize()
    app.run(debug=False, host='0.0.0.0', port=5000)
