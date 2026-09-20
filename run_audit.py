"""
Audit runner for Faith-XAI - bypasses numba DLL issues.
Monkey-patches numba before importing shap.
"""
import sys
import types

# Create a fake numba module to bypass import
fake_numba = types.ModuleType('numba')
def identity_decorator(*args, **kwargs):
    if args and callable(args[0]):
        return args[0]
    def wrapper(func):
        return func
    return wrapper

fake_numba.njit = identity_decorator
fake_numba.jit = identity_decorator
fake_numba.prange = range
fake_numba.config = types.SimpleNamespace(DISABLE_JIT=True)
sys.modules['numba'] = fake_numba
sys.modules['numba.core'] = types.ModuleType('numba.core')
sys.modules['numba.core.types'] = types.ModuleType('numba.core.types')

# Now run the actual main logic
import os
import joblib
import numpy as np
import tensorflow as tf

print("=" * 60)
print("FAITH-XAI AUDIT RUN")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")
print(f"NumPy version: {np.__version__}")

from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data, get_target_and_features, fit_preprocessors,
    save_preprocessors, transform_data, load_preprocessors, FEATURE_NAMES
)
from src.model import build_model, train_model, save_model
from sklearn.model_selection import train_test_split

# =====================================================
# 1. LOAD & PREPROCESS DATA
# =====================================================
print("\n--- Step 1: Loading Data ---")
df = load_data()
print(f"Raw data shape: {df.shape}")
print(f"Target distribution:\n{df['TARGET'].value_counts()}")

df = preprocess_data(df)
X_raw, y = get_target_and_features(df)
print(f"Features shape: {X_raw.shape}, Target shape: {y.shape}")
print(f"Class balance: {y.value_counts().to_dict()}")

# =====================================================
# 2. FIT PREPROCESSORS & TRAIN MODEL
# =====================================================
MODEL_PATH = "./models/black_box_loan_model.keras"
PREPROCESSORS_PATH = "./models"

model_exists = os.path.exists(MODEL_PATH)
preprocessors_exist = os.path.exists(os.path.join(PREPROCESSORS_PATH, "scaler.pkl"))

# Split raw data first to ensure no leakage
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)

if model_exists and preprocessors_exist:
    print("\n--- Step 2: Loading existing model ---")
    scaler, label_encoders, imputer_num, imputer_cat = load_preprocessors(PREPROCESSORS_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Transform without refitting
    X_train = transform_data(X_train_raw, imputer_num, imputer_cat, label_encoders, scaler)
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
else:
    print("\n--- Step 2: Training new model ---")
    X_train, imputer_num, imputer_cat, label_encoders, scaler = fit_preprocessors(X_train_raw)
    X_test = transform_data(X_test_raw, imputer_num, imputer_cat, label_encoders, scaler)
    save_preprocessors(scaler, label_encoders, imputer_num, imputer_cat)
    
    model = build_model(X_train.shape[1])
    history, X_train, X_test, y_train, y_test = train_model(
        model, X_train, y_train, X_test, y_test
    )
    save_model(model)
    
    # Print training metrics
    print("\n--- Training Metrics ---")
    for metric in history.history:
        final_val = history.history[metric][-1]
        print(f"  {metric}: {final_val:.4f}")

# =====================================================
# 3. EVALUATE MODEL
# =====================================================
print("\n--- Step 3: Model Evaluation ---")
model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate on test set
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
y_pred_prob = model.predict(X_test, verbose=0).reshape(-1)
y_pred_binary = (y_pred_prob >= 0.15).astype(int)

accuracy = accuracy_score(y_test, y_pred_binary)
try:
    auc = roc_auc_score(y_test, y_pred_prob)
except (ValueError, ZeroDivisionError):
    auc = "N/A"

print(f"Test Accuracy (threshold=0.15): {accuracy:.4f}")
print(f"Test AUC-ROC: {auc:.4f}" if isinstance(auc, float) else f"Test AUC-ROC: {auc}")
print(f"Test samples: {len(y_test)}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_binary, target_names=["Low Risk", "High Risk"]))

# =====================================================
# 4. SHAP EXPLANATIONS
# =====================================================
print("\n--- Step 4: SHAP Explanations ---")
import shap

X_train_np = X_train.values
background = shap.sample(X_train_np, 100)
background_mean = np.mean(X_train_np, axis=0)

def model_predict(x):
    return model.predict(x, verbose=0).reshape(-1)

explainer = shap.KernelExplainer(model_predict, background)

# Import XAI engine functions
from src.xai_engine import deletion_curve, compute_sensitivity, compute_trust_score
from src.preprocessing import preprocess_input
import pandas as pd

# =====================================================
# 5. INFERENCE: Low Risk User
# =====================================================
print("\n" + "=" * 60)
print("INFERENCE: Low Risk User")
print("=" * 60)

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
    "DAYS_BIRTH": -15000,
    "DAYS_EMPLOYED": -2000,
    "EXT_SOURCE_2": 0.7,
    "EXT_SOURCE_3": 0.6
}

x = preprocess_input(user_low_risk, scaler, label_encoders, imputer_num, imputer_cat)
prob = float(model.predict(x, verbose=0)[0][0])
decision = "High Risk" if prob >= 0.15 else "Low Risk"

print(f"Risk Probability: {prob:.4f} ({prob*100:.2f}%)")
print(f"Decision: {decision}")

# SHAP values
shap_vals = explainer.shap_values(x, nsamples=200)[0]
if len(shap_vals.shape) > 1:
    shap_vals = shap_vals[0]

explanation_df = pd.DataFrame({"feature": FEATURE_NAMES, "shap_value": shap_vals})
explanation_df["abs"] = explanation_df["shap_value"].abs()
explanation_df = explanation_df.sort_values("abs", ascending=False)

print("\nTop 5 Features:")
for _, row in explanation_df.head(5).iterrows():
    direction = "↑ increases risk" if row["shap_value"] > 0 else "↓ decreases risk"
    print(f"  {row['feature']:<25} {direction} (|SHAP|={row['abs']:.4f})")

# Deletion AUC
ranked = explanation_df["feature"].tolist()
del_scores = deletion_curve(model, x.copy(), ranked, background_mean)
del_scores = [prob] + del_scores
auc_del = np.trapz(del_scores, np.linspace(0, 1, len(del_scores)))

# Sensitivity
sensitivity = compute_sensitivity(model, explainer, x, nsamples=200)

# Trust
trust = compute_trust_score(auc_del, sensitivity)

print(f"\nFaithfulness (1 - Deletion AUC): {trust['faithfulness_score']:.4f}")
print(f"Robustness (1 - Sensitivity):    {trust['robustness_score']:.4f}")
print(f"Trust Score:                      {trust['trust_score']:.4f}")
print(f"Trust Label:                      {trust['trust_label']}")

# =====================================================
# 6. INFERENCE: High Risk User
# =====================================================
print("\n" + "=" * 60)
print("INFERENCE: High Risk User")
print("=" * 60)

user_high_risk = {
    "NAME_CONTRACT_TYPE": "Cash loans",
    "CODE_GENDER": "M",
    "FLAG_OWN_CAR": "Y",
    "FLAG_OWN_REALTY": "N",
    "NAME_EDUCATION_TYPE": "Secondary / secondary special",
    "NAME_INCOME_TYPE": "Working",
    "NAME_FAMILY_STATUS": "Single / not married",
    "AMT_INCOME_TOTAL": 50000,
    "AMT_CREDIT": 1500000,
    "AMT_ANNUITY": 60000,
    "AMT_GOODS_PRICE": 1200000,
    "DAYS_BIRTH": -9000,
    "DAYS_EMPLOYED": -200,
    "EXT_SOURCE_2": 0.05,
    "EXT_SOURCE_3": 0.05
}

x2 = preprocess_input(user_high_risk, scaler, label_encoders, imputer_num, imputer_cat)
prob2 = float(model.predict(x2, verbose=0)[0][0])
decision2 = "High Risk" if prob2 >= 0.15 else "Low Risk"

print(f"Risk Probability: {prob2:.4f} ({prob2*100:.2f}%)")
print(f"Decision: {decision2}")

# SHAP values
shap_vals2 = explainer.shap_values(x2, nsamples=200)[0]
if len(shap_vals2.shape) > 1:
    shap_vals2 = shap_vals2[0]

explanation_df2 = pd.DataFrame({"feature": FEATURE_NAMES, "shap_value": shap_vals2})
explanation_df2["abs"] = explanation_df2["shap_value"].abs()
explanation_df2 = explanation_df2.sort_values("abs", ascending=False)

print("\nTop 5 Features:")
for _, row in explanation_df2.head(5).iterrows():
    direction = "↑ increases risk" if row["shap_value"] > 0 else "↓ decreases risk"
    print(f"  {row['feature']:<25} {direction} (|SHAP|={row['abs']:.4f})")

# Deletion AUC
ranked2 = explanation_df2["feature"].tolist()
del_scores2 = deletion_curve(model, x2.copy(), ranked2, background_mean)
del_scores2 = [prob2] + del_scores2
auc_del2 = np.trapz(del_scores2, np.linspace(0, 1, len(del_scores2)))

sensitivity2 = compute_sensitivity(model, explainer, x2, nsamples=200)
trust2 = compute_trust_score(auc_del2, sensitivity2)

print(f"\nFaithfulness (1 - Deletion AUC): {trust2['faithfulness_score']:.4f}")
print(f"Robustness (1 - Sensitivity):    {trust2['robustness_score']:.4f}")
print(f"Trust Score:                      {trust2['trust_score']:.4f}")
print(f"Trust Label:                      {trust2['trust_label']}")

# Counterfactuals
from src.xai_engine import generate_counterfactuals
if decision2 == "High Risk":
    print("\nCounterfactuals:")
    cfs = generate_counterfactuals(
        user_high_risk, model, scaler, label_encoders,
        imputer_num, imputer_cat, threshold=0.15
    )
    for cf in cfs:
        print(f"  💡 {cf}")

print("\n" + "=" * 60)
print("AUDIT COMPLETE")
print("=" * 60)
