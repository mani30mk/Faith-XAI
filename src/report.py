
import numpy as np

def generate_text_explanation(df):
    explanations = []
    for _, row in df.head(3).iterrows():
        feature = row["feature"]
        value = row["shap_value"]
        if value < -0.1: explanations.append(f"{feature} reduces default risk.")
        elif value > 0.1: explanations.append(f"{feature} increases default risk.")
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

    # 5. User Feedback
    if 'user_study' in report:
        print(f"\n5. USER FEEDBACK (XEQ Scale)")
        print("-" * 50)
        ratings = report['user_study']['user_ratings']
        print(f"   • Trust: {ratings.get('trust')}/5 | Understanding: {ratings.get('understanding')}/5 | Actionability: {ratings.get('actionability')}/5")
        print(f"   • XEQ Score: {report['user_study']['xeq_score']:.2f}/5.0")
    
    print("="*60 + "\n")
