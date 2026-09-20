import requests
import json
import numpy as np

BASE_URL = "http://127.0.0.1:5000"

# 5 distinct applicants
applicants = [
    {
        "name": "Applicant 1 (Default)",
        "payload": {
            "income": 150000,
            "credit": 500000,
            "annuity": 25000,
            "goods_price": 450000,
            "age": 35,
            "years_employed": 5,
            "ext_source_2": 0.5,
            "ext_source_3": 0.5,
            "gender": "M",
            "education": "Higher education",
            "income_type": "Working",
            "family_status": "Married",
            "own_car": "Y",
            "own_realty": "Y",
            "contract_type": "Cash loans"
        }
    },
    {
        "name": "Applicant 2 (High Risk)",
        "payload": {
            "income": 50000,
            "credit": 800000,
            "annuity": 45000,
            "goods_price": 750000,
            "age": 22,
            "years_employed": 1,
            "ext_source_2": 0.15,
            "ext_source_3": 0.12,
            "gender": "M",
            "education": "Lower secondary",
            "income_type": "Working",
            "family_status": "Single / not married",
            "own_car": "N",
            "own_realty": "N",
            "contract_type": "Cash loans"
        }
    },
    {
        "name": "Applicant 3 (Low Risk)",
        "payload": {
            "income": 350000,
            "credit": 200000,
            "annuity": 12000,
            "goods_price": 200000,
            "age": 52,
            "years_employed": 20,
            "ext_source_2": 0.75,
            "ext_source_3": 0.82,
            "gender": "F",
            "education": "Higher education",
            "income_type": "Commercial associate",
            "family_status": "Married",
            "own_car": "Y",
            "own_realty": "Y",
            "contract_type": "Cash loans"
        }
    },
    {
        "name": "Applicant 4 (Revolving)",
        "payload": {
            "income": 120000,
            "credit": 150000,
            "annuity": 7500,
            "goods_price": 150000,
            "age": 29,
            "years_employed": 3,
            "ext_source_2": 0.42,
            "ext_source_3": 0.58,
            "gender": "F",
            "education": "Secondary / secondary special",
            "income_type": "State servant",
            "family_status": "Civil marriage",
            "own_car": "N",
            "own_realty": "Y",
            "contract_type": "Revolving loans"
        }
    },
    {
        "name": "Applicant 5 (Elderly Pensioner)",
        "payload": {
            "income": 90000,
            "credit": 300000,
            "annuity": 18000,
            "goods_price": 270000,
            "age": 64,
            "years_employed": 0,
            "ext_source_2": 0.62,
            "ext_source_3": 0.49,
            "gender": "F",
            "education": "Secondary / secondary special",
            "income_type": "Pensioner",
            "family_status": "Widow",
            "own_car": "N",
            "own_realty": "Y",
            "contract_type": "Cash loans"
        }
    }
]

print("Testing reproducibility of /explain across 5 applicants (2 calls each)...")
all_passed = True

for app in applicants:
    print(f"\n--- {app['name']} ---")
    r1 = requests.post(f"{BASE_URL}/explain", json=app["payload"]).json()
    r2 = requests.post(f"{BASE_URL}/explain", json=app["payload"]).json()
    
    # Compare top features
    f1 = [(tf["feature"], tf["impact"], tf["direction"]) for tf in r1.get("top_features", [])]
    f2 = [(tf["feature"], tf["impact"], tf["direction"]) for tf in r2.get("top_features", [])]
    
    features_match = (f1 == f2)
    faith_match = (r1.get("faithfulness_percentile") == r2.get("faithfulness_percentile"))
    stab_match = (r1.get("top3_stability_sigma_010") == r2.get("top3_stability_sigma_010"))
    
    print(f"Top features identical: {features_match}")
    if not features_match:
        print(f"  Call 1: {f1}")
        print(f"  Call 2: {f2}")
        all_passed = False
        
    print(f"Faithfulness percentile match: {faith_match} ({r1.get('faithfulness_percentile')} vs {r2.get('faithfulness_percentile')})")
    if not faith_match:
        all_passed = False
        
    print(f"Top-3 stability match: {stab_match} ({r1.get('top3_stability_sigma_010')} vs {r2.get('top3_stability_sigma_010')})")
    if not stab_match:
        all_passed = False

print(f"\n==========================================")
print(f"OVERALL REPRODUCIBILITY RESULT: {'PASS' if all_passed else 'FAIL'}")
print(f"==========================================")
