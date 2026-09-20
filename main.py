
import os
import joblib
import numpy as np
import shap
import tensorflow as tf
from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data, get_target_and_features, fit_preprocessors, 
    save_preprocessors, transform_data, load_preprocessors
)
from src.model import build_model, train_model, save_model
from src.inference import infer_loan_decision
from src.report import print_audit_report
from sklearn.model_selection import train_test_split

# =====================================================
# Main Execution Flow
# =====================================================

def main():
    MODEL_PATH = "./models/black_box_loan_model.keras"
    PREPROCESSORS_PATH = "./models"
    
    # Check if model and preprocessors already exist
    model_exists = os.path.exists(MODEL_PATH)
    preprocessors_exist = os.path.exists(os.path.join(PREPROCESSORS_PATH, "scaler.pkl"))
    
    if model_exists and preprocessors_exist:
        print("✅ Found existing trained model. Skipping training...")
        # Load preprocessors using helper
        scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREPROCESSORS_PATH)
        
        # Load model
        model = tf.keras.models.load_model(MODEL_PATH)
        
        # Load data and transform without refitting to prevent leakage
        df = load_data()
        df = preprocess_data(df)
        X_raw, y = get_target_and_features(df)
        
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train = transform_data(X_train_raw, imputer_num, imputer_cat, label_encoders, scaler)
        X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
    else:
        print("🔄 Training new model...")
        # 1. Load Data
        df = load_data()
        
        # 2. Preprocessing: Split BEFORE fitting preprocessors (strictly no data leakage)
        df = preprocess_data(df)
        X_raw, y = get_target_and_features(df)
        
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train, imputer_num, imputer_cat, label_encoders, scaler = fit_preprocessors(X_train_raw)
        X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
        save_preprocessors(scaler, label_encoders, imputer_num, imputer_cat)
        
        # 3. Model Training (with class imbalance handling)
        model = build_model(X_train.shape[1])
        history, X_train, X_test, y_train, y_test = train_model(
            model, X_train, y_train, X_test, y_test
        )
        save_model(model)
    
    # 4. Setup XAI
    # Reload model ensures we have the saved version state
    model = tf.keras.models.load_model("./models/black_box_loan_model.keras")
    
    # Background for SHAP
    X_train_np = X_train.values
    background = shap.sample(X_train_np, 100) # Use 100 samples
    background_mean = np.mean(X_train_np, axis=0)
    
    def model_predict(x):
        return model.predict(x, verbose=0).reshape(-1)
    
    explainer = shap.KernelExplainer(model_predict, background)
    
    # 5. Example Usage
    
    # Example 1: Low Risk Customer
    user_low_risk = {
        "NAME_CONTRACT_TYPE": "Cash loans",
        "CODE_GENDER": "F",
        "FLAG_OWN_CAR": "N",
        "FLAG_OWN_REALTY": "Y",
        "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_INCOME_TYPE": "State servant",
        "NAME_FAMILY_STATUS": "Married",
        "AMT_INCOME_TOTAL": 200000,
        "AMT_CREDIT": 500000,
        "AMT_ANNUITY": 25000,
        "AMT_GOODS_PRICE": 450000,
        "DAYS_BIRTH": -15000,   # ~41 years old
        "DAYS_EMPLOYED": -2000, # ~5 years employed
        "EXT_SOURCE_2": 0.7,    # High score (good)
        "EXT_SOURCE_3": 0.6     # Good score
    }
    
    print("\n--- INFERENCE: Low Risk User ---")
    result = infer_loan_decision(
        user_low_risk, model, scaler, label_encoders, explainer, 
        imputer_num, imputer_cat, background_mean
    )
    print_audit_report(result)
    
    # Example 2: High Risk Customer (Extreme)
    user_high_risk = {
        "NAME_CONTRACT_TYPE": "Cash loans",
        "CODE_GENDER": "M",
        "FLAG_OWN_CAR": "Y",
        "FLAG_OWN_REALTY": "N",
        "NAME_EDUCATION_TYPE": "Secondary / secondary special",
        "NAME_INCOME_TYPE": "Working",
        "NAME_FAMILY_STATUS": "Single / not married",
        "AMT_INCOME_TOTAL": 50000,        # Very Low Income
        "AMT_CREDIT": 1500000,            # Very High Loan 
        "AMT_ANNUITY": 60000,
        "AMT_GOODS_PRICE": 1200000,
        "DAYS_BIRTH": -9000,
        "DAYS_EMPLOYED": -200,
        "EXT_SOURCE_2": 0.05,             # Extremely risky score
        "EXT_SOURCE_3": 0.05              # Extremely risky score
    }
    
    print("\n--- INFERENCE: High Risk User ---")
    result_high = infer_loan_decision(
        user_high_risk, model, scaler, label_encoders, explainer, 
        imputer_num, imputer_cat, background_mean
    )
    print_audit_report(result_high)

if __name__ == "__main__":
    main()
