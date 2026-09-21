
import numpy as np

FEATURE_DISPLAY_NAMES = {
    "AMT_INCOME_TOTAL": "Income",
    "AMT_CREDIT": "Loan Amount",
    "AMT_ANNUITY": "Annual Payment",
    "AMT_GOODS_PRICE": "Goods Price",
    "EXT_SOURCE_2": "External Score 2",
    "EXT_SOURCE_3": "External Score 3",
    "YEARS_BIRTH": "Age",
    "DAYS_BIRTH": "Age",
    "YEARS_EMPLOYED": "Employment Years",
    "DAYS_EMPLOYED": "Employment Years",
    "NAME_CONTRACT_TYPE": "Contract Type",
    "CODE_GENDER": "Gender",
    "FLAG_OWN_CAR": "Owns Car",
    "FLAG_OWN_REALTY": "Owns Property",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_INCOME_TYPE": "Income Type",
    "NAME_FAMILY_STATUS": "Family Status"
}

def format_feature_value(feature, val):
    if val is None:
        return ""
    if feature in ("DAYS_BIRTH", "YEARS_BIRTH"):
        age = abs(val) // 365 if abs(val) > 150 else val
        return f"{int(age)}"
    if feature in ("DAYS_EMPLOYED", "YEARS_EMPLOYED"):
        yrs = abs(val) / 365 if abs(val) > 100 else val
        return f"{yrs:.1f}" if isinstance(yrs, float) else f"{yrs}"
    if feature in ("EXT_SOURCE_2", "EXT_SOURCE_3"):
        return f"{float(val):.2f}"
    if feature in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
        return f"{float(val):,.0f}"
    return str(val)

def generate_text_explanation(df, user_input=None):
    explanations = []
    alt_map = {
        "YEARS_BIRTH": "DAYS_BIRTH",
        "DAYS_BIRTH": "YEARS_BIRTH",
        "YEARS_EMPLOYED": "DAYS_EMPLOYED",
        "DAYS_EMPLOYED": "YEARS_EMPLOYED"
    }
    for _, row in df.head(3).iterrows():
        feature = row["feature"]
        display_name = FEATURE_DISPLAY_NAMES.get(feature, feature)
        shap_val = row["shap_value"]
        
        val_str = ""
        if user_input and feature in user_input:
            val_str = f" ({format_feature_value(feature, user_input[feature])})"
        elif user_input:
            alt = alt_map.get(feature)
            if alt and alt in user_input:
                val_str = f" ({format_feature_value(feature, user_input[alt])})"
        
        if shap_val > 0:
            explanations.append(f"{display_name}{val_str} raises the risk score by {abs(shap_val):.2f}.")
        elif shap_val < 0:
            explanations.append(f"{display_name}{val_str} lowers the risk score by {abs(shap_val):.2f}.")
        else:
            explanations.append(f"{display_name}{val_str} has no impact on the risk score.")
            
    return explanations

def generate_audit_report(
    decision, 
    probability, 
    explanation_df, 
    text_explanation, 
    auc_del, 
    sensitivity,
    trust,
    **kwargs
):
    return {
        "prediction": {"decision": decision, "confidence": round(probability, 4)},
        "top_explanatory_features": explanation_df.head(5).to_dict(orient="records"),
        "human_readable_explanation": text_explanation,
        "faithfulness": {"auc_deletion": round(auc_del, 4), "score": round(trust["faithfulness_score"], 4)},
        "robustness": {"max_sensitivity": round(sensitivity, 4), "score": round(trust["robustness_score"], 4)},
        "final_trust_assessment": trust,
        "counterfactuals": kwargs.get("counterfactuals", None)
    }

def print_audit_report(report):
    print("\n" + "="*60)
    print(f"📊 FAITH-XAI AUDIT REPORT")
    print("="*60)
    
    # 1. Prediction
    decision = report['prediction']['decision']
    prob = report['prediction']['confidence']
    color = "🟢" if decision == "Low Risk" else "🔴"
    print(f"\n1. MODEL DECISION: {color} {decision} (Risk Probability: {prob:.2%})")
    
    # 2. Key Drivers
    print(f"\n2. KEY DRIVERS (Top Factors Influencing this Decision)")
    print("-" * 50)
    for feat in report['top_explanatory_features']:
        direction = "Risk ⬆️" if feat['shap_value'] > 0 else "Risk ⬇️"
        print(f"   • {feat['feature']:<25} : {direction:<10} (Impact: {feat['abs']:.4f})")
    
    if report['human_readable_explanation']:
        print("\n   📝 Logic: " + " ".join(report['human_readable_explanation']))

    # 3. Trust Score
    trust = report['final_trust_assessment']
    print(f"\n3. TRUST ASSESSMENT: {trust['trust_label']}")
    print("-" * 50)
    print(f"   • Faithfulness (Deletion AUC): {report['faithfulness']['score']:.2f} (AUC: {report['faithfulness']['auc_deletion']})")
    print(f"   • Robustness (Sensitivity):    {report['robustness']['score']:.2f} (Max Diff: {report['robustness']['max_sensitivity']})")
    print(f"   • Overall Trust Score:         {trust['trust_score']:.2f}/1.0")
    
    # 4. Actionability (Counterfactuals)
    print(f"\n4. ACTIONABILITY (How to flip this decision?)")
    print("-" * 50)
    if report['counterfactuals']:
        for cf in report['counterfactuals']:
            print(f"   💡 {cf}")
    elif decision == "High Risk":
        print("   ⚠️ No simple linear changes found to reverse this decision.")
    else:
        print("   ✅ No actions needed (Already Low Risk).")

    print("="*60 + "\n")

