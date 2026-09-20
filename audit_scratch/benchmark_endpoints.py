"""
Benchmark /explain (served vs audit modes) latency and verify payload responses.
"""
import time
import requests
import json

payload = {
    "income": 150000,
    "credit": 500000,
    "annuity": 25000,
    "goods_price": 450000,
    "age": 35,
    "years_employed": 5,
    "contract_type": "Cash loans",
    "gender": "M",
    "own_car": "Y",
    "own_realty": "Y",
    "education": "Higher education",
    "income_type": "Working",
    "family_status": "Married",
    "ext_source_2": 0.65,
    "ext_source_3": 0.55
}

print("Benchmarking /explain served mode (3 runs)...")
times_served = []
res_served = None
for i in range(3):
    t0 = time.time()
    res_served = requests.post("http://127.0.0.1:5000/explain", json=payload)
    elapsed = time.time() - t0
    times_served.append(elapsed)
    print(f"  Served run {i+1}: {elapsed:.3f}s (Status: {res_served.status_code})")

data_served = res_served.json()
mean_served = sum(times_served) / len(times_served)
print(f"Mean served latency: {mean_served:.3f}s")
print(f"  faithfulness_percentile: {data_served.get('faithfulness_percentile')}")
print(f"  top3_stability_sigma_010: {data_served.get('top3_stability_sigma_010')}")

print("\nBenchmarking /explain?mode=audit (1 run)...")
t1 = time.time()
res_audit = requests.post("http://127.0.0.1:5000/explain?mode=audit", json=payload)
lat_audit = time.time() - t1
print(f"Audit run 1: {lat_audit:.3f}s (Status: {res_audit.status_code})")

data_audit = res_audit.json()
print(f"  mode: {data_audit.get('mode')}")
print(f"  faithfulness_percentile: {data_audit.get('faithfulness_percentile')}")
print(f"  top3_stability_sigma_010: {data_audit.get('top3_stability_sigma_010')}")

results = {
    "served_latency": {
        "mean_s": round(mean_served, 3),
        "runs_s": [round(x, 3) for x in times_served],
        "configuration": {
            "shap_nsamples": 200,
            "robustness_runs": 3,
            "robustness_nsamples": 100,
            "robustness_sigma": 0.10
        }
    },
    "audit_latency": {
        "mean_s": round(lat_audit, 3),
        "runs_s": [round(lat_audit, 3)],
        "configuration": {
            "shap_nsamples": 1000,
            "robustness_runs": 10,
            "robustness_nsamples": 1000,
            "robustness_sigma": 0.10
        }
    },
    "sample_applicant_comparison": {
        "served": {
            "faithfulness_pct": data_served.get("faithfulness_percentile"),
            "top3_stability": data_served.get("top3_stability_sigma_010")
        },
        "audit": {
            "faithfulness_pct": data_audit.get("faithfulness_percentile"),
            "top3_stability": data_audit.get("top3_stability_sigma_010")
        }
    }
}

with open("reports/mode_latency_benchmark.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nSaved benchmark report to reports/mode_latency_benchmark.json")
