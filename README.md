# FAITH-XAI

### Explainable AI for Fair & Trustworthy Loan Risk Assessment

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.0+-orange?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Flask-Web_App-green?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/SHAP-XAI-purple?style=for-the-badge" alt="SHAP">
</p>

---

## Overview

**FAITH-XAI** is an Explainable Artificial Intelligence (XAI) system designed for transparent and trustworthy loan risk assessment. It combines deep learning with state-of-the-art explanation techniques to provide:

- **Accurate Predictions** — Neural network model for loan default risk with Platt probability calibration
- **Transparent Explanations** — SHAP-based feature importance analysis with thread-safe serving
- **Quality Metrics** — Non-parametric combinatorial faithfulness percentile and scale-free top-3 stability
- **Actionable Insights** — Bounded counterfactual suggestions to improve loan outcomes

---

## Features

| Feature | Description |
|---------|-------------|
| **Risk Prediction** | Binary classification (Low/High Risk) at validation cost-optimal raw threshold $\tau^* = 0.51$ (Platt calibrated display $\tau_{\text{cal}} = 0.088741$) |
| **Key Drivers** | Top 5 features influencing each decision with impact direction |
| **Faithfulness (v3)** | Non-parametric percentile rank against exhaustive combinatorial oracle ($\binom{15}{3} = 455$ subsets; pass criterion $\ge 0.95$) |
| **Robustness (v3)** | Scale-free Top-3 stability and Spearman correlation under numeric perturbation ($\sigma=0.10$ headline benchmark) |
| **Counterfactuals** | Actionable changes to flip high-risk decisions with dependent loan field co-scaling |
| **Interactive UI** | Modern dark-themed web dashboard with decoupled quality metrics |

---

## Screenshots

### Input Form
Clean, organized form for entering loan application details.

### Results Dashboard
```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  LOW RISK                                                                       │
│  Risk score 0.4812 (flag threshold 0.51)                                        │
│  Estimated default probability: 8.24% (Platt calibrated)                        │
├─────────────────────────────────────────────────────────────────────────────────┤
│  Key Drivers             │  Explanation Quality │
│  ─────────────────────   │  ─────────────────── │
│  Education      ↓ 0.0172 │  Faithfulness (k=3): │
│  Gender         ↑ 0.0144 │    96th Percentile   │
│  Goods Price    ↑ 0.0118 │  Top-3 Stability:    │
│  Income Type    ↑ 0.0090 │    97% at σ = 0.10   │
│  Owns Car       ↑ 0.0078 │                      │
├─────────────────────────────────────────────────┤
│  Actionability           │  Explanation         │
│  No actions needed       │  The model analyzed  │
│  (Already Low Risk)      │  all input features  │
└─────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip
- Kaggle API credentials

### Installation

```bash
# Clone the repository
git clone https://github.com/mani30mk/Faith-XAI.git
cd Faith-XAI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Configure Kaggle API (Required)

The dataset is downloaded automatically via `kagglehub`, which requires Kaggle credentials:

1. Go to [kaggle.com](https://www.kaggle.com) → Account → Create New API Token
2. This downloads a `kaggle.json` file
3. Place it in the correct location:
   - **Linux/Mac**: `~/.kaggle/kaggle.json`
   - **Windows**: `C:\Users\<YourUsername>\.kaggle\kaggle.json`
4. Set permissions (Linux/Mac only): `chmod 600 ~/.kaggle/kaggle.json`

### Run the Application

```bash
# Train model + run inference examples (uses local application_train.csv)
python main.py

# Evaluate model performance on test set
python src/evaluate.py

# Run the complete automated test suite
pytest tests/ -v

# Start the Flask web server
python app.py
```

Open **http://localhost:5000** in your browser.

---

## Architecture & Data Flow

```mermaid
graph TD
    A["application_train.csv<br/>(307,511 rows × 122 cols)"] -->|data_loader.py| B["Cleaned 15 Features<br/>(DAYS engineered to YEARS)"]
    B -->|"train_test_split(64% train / 16% val / 20% test)"| C["Train Raw, Val Raw, Test Raw"]
    C -->|"fit_preprocessors(Train Raw)"| D["Fitted Imputers, Encoders, Scaler"]
    D -->|"transform_data(Val & Test Raw)"| E["X_train / X_val / X_test (float32)"]
    E -->|"train_model(class_weight, EarlyStopping)"| F["models/black_box_loan_model.keras<br/>AUC-ROC: 0.7373"]
    
    subgraph "Inference & Explanation Service (app.py)"
        G["User Input JSON"] -->|"POST /predict & POST /explain"| H["preprocess_input()"]
        H -->|"model.predict(verbose=0)"| I["Risk Score (Threshold = 0.51)<br/>Platt Calibrated Display (0.0887)"]
        I --> J["SHAP KernelExplainer (Thread-Safe)"]
        J --> K["Exhaustive Combinatorial Oracle (k=3, 5)<br/>(Faithfulness v3 Percentile Rank)"]
        J --> L["Numeric Perturbation Stability (σ=0.10)<br/>(Robustness v3 Top-3 Overlap & Spearman)"]
        K & L --> M["Decoupled Explanation Quality Metrics<br/>(No Composite Score)"]
        I -->|"High Risk Decision"| N["Bounded Counterfactuals<br/>(Dependent fields co-scaled)"]
    end
```

<!-- Real serving flow: The frontend submits to POST /predict, which bundles raw prediction and full online explanation (SHAP n=200, 3-run top-3 stability at sigma=0.10, k=3 faithfulness percentile) in a single request taking ~2.4–2.5 s; /feedback is called asynchronously upon user rating. -->

---

## 📁 Project Structure

```
FAITH-XAI/
├── app.py                  # Flask web server (/predict, /explain, /health, /feedback)
├── main.py                 # CLI entry point (training + inference)
├── requirements.txt        # Pinned dependencies (numpy<2, tensorflow, shap)
├── requirements.lock       # Frozen environment lockfile
├── pytest.ini              # Pytest configuration
│
├── src/                    # Core modules
│   ├── config.py           # Centralized thresholds (0.55), metric version (v2), weights, and logging
│   ├── data_loader.py      # Local dataset loader
│   ├── preprocessing.py    # Leakage-free feature engineering & mode fallback
│   ├── model.py            # Neural network architecture with EarlyStopping & class_weight
│   ├── xai_engine.py       # SHAP, deletion curve AUC, sensitivity, counterfactuals
│   ├── inference.py        # Inference pipeline orchestrator
│   ├── evaluate.py         # Evaluation reporter (AUC-ROC, PR-AUC, confusion matrix)
│   └── report.py           # Console and dictionary report generator
│
├── tests/                  # Automated pytest suite
│   ├── test_threshold.py
│   ├── test_deletion_auc.py
│   ├── test_trust_score.py
│   ├── test_preprocessing.py
│   ├── test_model_shapes.py
│   ├── test_counterfactuals.py
│   └── test_api.py
│
├── reports/                # Evaluation & distribution reports
│   ├── model_eval.json
│   ├── model_eval.md
│   └── threshold_sweep.json
│
├── models/                 # Serialized model & preprocessor artifacts
│   ├── black_box_loan_model.keras
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   └── imputer_*.pkl
│
├── templates/              # HTML single-page dashboard
│   └── index.html
│
└── static/                 # Frontend styling and scripts
    ├── css/style.css
    └── js/main.js
```

---

## Model Performance & Threshold Optimization

Evaluated on 61,503 held-out test applicants from `application_train.csv` (4,965 defaults):

| Metric | Cost-Optimal ($\tau^* = 0.51$) | Standard ($\tau = 0.50$) | Legacy ($\tau = 0.15$) |
|---|---|---|---|
| **Precision** | **16.35%** (0.1635) | 15.81% (0.1581) | 8.32% (0.0832) |
| **Recall (Default Detection)** | **63.34%** (3,145 / 4,965) | 66.34% (3,294 / 4,965) | 99.44% (4,937 / 4,965) |
| **F1 Score** | **0.2599** | 0.2553 | 0.1536 |
| **False Positives (False Alarms)** | **16,095** | 17,536 | 54,398 |
| **False Negatives (Missed Defaults)** | 1,820 | 1,671 | **28** |
| **Test Expected Cost ($10 \cdot \text{FN} + 1 \cdot \text{FP}$)** | **34,295** | 34,246 | 54,678 |
| **Validation Cost ($N=49,202$)** | **27,231** (Minimum) | 27,249 | 43,842 |
| **Global AUC-ROC / PR-AUC** | **0.7373 / 0.2192** | 0.7373 / 0.2192 | 0.7373 / 0.2192 |

> [!NOTE]
> **Threshold Selection ($\tau^* = 0.51$):** Selected via a 3-way split validation-set cost sweep (64% train / 16% val / 20% test). While $\tau = 0.15$ achieves near-perfect recall, it flags over 88% of all legitimate applicants as defaulters (54,398 false alarms). The cost-optimal threshold $\tau = 0.51$ cuts false alarms by **70.4%** while minimizing expected financial loss.
>
> **Probability Calibration:** The raw score threshold ($\tau^* = 0.51$) drives all lending decisions and SHAP attributions. For transparent display to loan officers, Platt scaling maps raw scores into calibrated default probabilities with threshold $\tau_{\text{cal}} = 0.088741$, guaranteeing 100% decision agreement between raw and calibrated representations.

---

## Explainability & Quality Metrics (v3 Framework)

The system replaces legacy composite scores with decoupled, rigorous explanation quality metrics:

| Metric | Formulation | Purpose & Standards |
|---|---|---|
| **Faithfulness (v3)** | $\text{Percentile Rank}_{C(15, 3)}(\Delta_{\text{SHAP}})$ | Signed prediction drop ranked against all $\binom{15}{3} = 455$ exhaustive combinatorial subsets. **Primary Pass Criterion: $\ge 0.95$**. |
| **Combinatorial Oracle Ratio** | $\frac{\Delta_{\text{SHAP}}}{\max_{S} \Delta_S}$ (unclipped) | Relative fidelity compared to the exhaustive combinatorial upper bound. |
| **Robustness (v3)** | $0.5 \cdot \overline{\text{Overlap}}_3 + 0.5 \cdot \max(0, \bar{r}_s)$ | Top-3 feature identity conservation + Spearman rank correlation under numerical-only noise ($\sigma=0.10$ headline benchmark). |
| **Counterfactuals** | Income $\uparrow$ (+50% cap) & Credit $\downarrow$ (-50% cap) | Actionable changes flipping High Risk to Low Risk while co-scaling dependent loan terms. |

### Empirical Robustness Sweep vs. Chance Baselines
Evaluated across 30 test cohort applicants ($n_{\text{samples}}=1000$, 10 runs per $\sigma$):
- **Perturbed Features (8 Numerical):** `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `YEARS_BIRTH`, `YEARS_EMPLOYED`, `EXT_SOURCE_2`, `EXT_SOURCE_3`.
- **Unperturbed Features (7 Categorical):** Zero noise added.

| Perturbation Scale ($\sigma$) | Mean Top-3 Overlap | Median Overlap | Mean Spearman ($r_s$) | Median Spearman | Robustness v3 Score |
|---|---|---|---|---|---|
| **$\sigma = 0.00$ (Deterministic Control)** | **1.0000** | 1.0000 | **1.0000** | 1.0000 | **1.0000** |
| **$\sigma = 0.01$ (Standard Noise)** | **0.9967** | 1.0000 | **0.9151** | 0.9436 | **0.9559** |
| **$\sigma = 0.05$** | **0.9600** | 0.9667 | **0.7086** | 0.7303 | **0.8343** |
| **$\sigma = 0.10$ (HEADLINE BENCHMARK)** | **0.9289** | **0.9667** | **0.5645** | **0.5827** | **0.7467** |
| **$\sigma = 0.20$ (Stress Scale)** | **0.8722** | 0.8667 | **0.4253** | 0.4357 | **0.6488** |
| **Chance Baseline (Random Ranking)** | **0.2000** | 0.2000 | **0.0000** | 0.0000 | **0.1000** |

*Note on $\sigma=0.01$ Spearman:* Mean Spearman is 0.915107 (rounds to 0.9151, identical to old cohort mean to 4 decimals by coincidence), with median 0.9436. Raw per-applicant arrays are dumped to `reports/robustness_raw_arrays.json`.

### Faithfulness Pass Rates on 100 Test Applicants
- **Primary Criterion ($k=3$ Percentile $\ge 0.95$):** **38.0%** pass rate.
- **Secondary Criteria:** $k=5 \ge 0.95$ (24.0%), Joint Mean $\ge 0.95$ (28.0%), Both $k=3, 5 \ge 0.95$ (19.0%).
- **Negative Controls:** Shuffled SHAP = **1.0%** ($\alpha=0.05$ type-I error rate), Reversed SHAP = **0.0%** pass rate.
- **Statistical Significance:** Paired Wilcoxon real vs. random $p = 3.96 \times 10^{-14}$.

### Measured Service Latencies
- **Fast Prediction (`POST /predict` standalone):** Mean = **89.6 ms** (Median = 87.3 ms, Min = 76.4 ms, Max = 131.2 ms).
- **Full Explanation (`POST /explain`):** Mean = **2,489.4 ms** (~2.49 s, Median = 2,481.7 ms, thread-safe with explainer mutex).
- **Interactive Serving Flow & Timings:** The frontend web form calls `POST /predict` (with default explanation enabled), executing both raw prediction and the online explanation pipeline in a single round-trip taking ~2.4–2.5 s. The `/feedback` endpoint records user evaluation ratings (confidence, understanding, actionability, quality score) into `models/feedback_log.jsonl` (gitignored).
- **Benchmarking Host Environment:** Measured locally on a Windows 11 host equipped with a 12th Gen Intel Core i5-12500H CPU (12 cores, 16 threads) and 8 GB RAM.

### Served vs. Audit Profile

To balance interactive operational latency with analytical rigor, the system supports two explainer configurations: the online **Served Profile** (default interactive quick estimate) and the offline **Audit Profile** (deep research audit).

Both profiles were empirically validated against the identical 100-applicant faithfulness cohort and 30-applicant robustness cohort from the test partition:

| Metric / Dimension | Offline Audit Profile | Online Served Profile | Direct Comparison / Difference |
|---|---|---|---|
| **SHAP Sampling Budget ($n_{\text{samples}}$)** | **1,000** | **200** | $5\times$ compute reduction |
| **Robustness Budget ($\sigma=0.10$)** | **10 runs** @ $n_{\text{samples}}=1000$ | **3 runs** @ $n_{\text{samples}}=100$ | $33\times$ perturbation speedup |
| **$k=3$ Faithfulness $\ge 0.95$ Pass Rate** | **38.0%** (38 / 100) | **38.0%** (38 / 100) | **0.0%** (Exact parity maintained) |
| **Mean Faithfulness Percentile** | **0.7784** (~0.778) | **0.7906** (Median: 0.8967) | +0.0122 (+1.57% deviation) |
| **Top-3 Feature Overlap ($\sigma=0.10$)** | **0.9289** (~0.929) | **0.9000** (Median: 0.8889) | -0.0289 (-3.11% conservation) |
| **Spearman Rank Correlation ($\sigma=0.10$)** | **0.5645** (~0.565) | **0.5287** (Median: 0.5613) | -0.0358 (-6.34% ranking drift) |
| **Robustness v3 Combined Score** | **0.7467** | **0.7151** | -0.0316 (-4.23%) |
| **Served vs. Audit SHAP Rank Correlation** | 1.0000 (Self) | **0.8339** (Mean Spearman) | High feature attribution fidelity |
| **Endpoint Latency (`POST /explain`)** | **29.14 s** (`?mode=audit`) | **2.40 s** (`?mode=served`) | **$12.1\times$ faster operational serving** |

#### Key Insights:
1. **Pass Rate Invariance:** The primary faithfulness pass criterion ($k=3$ percentile $\ge 0.95$) achieves an exact match (**38.0% vs. 38.0%**), proving that reducing SHAP samples to 200 does not inflate or degrade underwriting validation decisions.
2. **Attribution Alignment:** The mean Spearman rank correlation between served SHAP vectors ($n=200$) and audit ground-truth vectors ($n=1000$) across the 100 test applicants is **0.8339**, confirming high preservation of key driver orderings.
3. **UI Transparency:** All dashboard metrics are explicitly badged **"Quick Estimate"** to clearly convey to underwriters that runtime values reflect the fast serving configuration.
4. **On-Demand Audit Mode:** Loan underwriters or compliance officers can invoke the deep audit configuration directly by appending `?mode=audit` to `POST /explain` or passing `{"mode": "audit"}` in the request payload.

---

## ⚠️ Known Limitations

1. **Off-Distribution Deletion:** Ablation in deletion curves and the combinatorial oracle substitutes reference background means, which can generate synthetic feature combinations lying off the empirical data manifold.
2. **Single Dataset:** Validated exclusively on the Kaggle Home Credit Default Risk dataset; cross-portfolio generalization to other institutional lending regimes is unverified.
3. **Audit Sample Sizes:** Offline statistical verification was performed on finite test cohorts (100 applicants for combinatorial faithfulness; 30 applicants for multi-$\sigma$ robustness sweeps).
4. **No Formal Fairness Audit:** Neither demographic parity, equalized odds, nor disparate impact across protected demographic groups have been formally audited.
5. **Sensitive Attributes as Model Inputs (`CODE_GENDER`):** retained as a known limitation; not suitable for real lending; fairness audit is future work.
6. **Absence of Explanation Ground Truth:** Faithfulness and robustness measure model fidelity and ranking stability against negative controls; they do not represent ground-truth causal mechanisms of human borrower creditworthiness.
7. **Serialized Serving Lock:** Because `KernelExplainer` sampling relies on shared state, `/explain` requests are serialized by a process-level `threading.Lock()`, resulting in single-request queuing throughput (~2.5 s per explanation on an Intel i5-12500H machine).

---

## Tech Stack

- **Backend**: Python, Flask, TensorFlow/Keras
- **XAI**: SHAP, Custom metrics (Deletion/Insertion curves)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **ML Pipeline**: scikit-learn (preprocessing), joblib (serialization)

---

## 📊 Input Features

| Feature | Description |
|---------|-------------|
| `AMT_CREDIT` | Loan amount |
| `AMT_INCOME_TOTAL` | Annual income |
| `AMT_ANNUITY` | Annual payment |
| `AMT_GOODS_PRICE` | Goods price for loan |
| `EXT_SOURCE_2/3` | External credit scores |
| `DAYS_BIRTH` | Age in days |
| `DAYS_EMPLOYED` | Employment duration |
| `CODE_GENDER` | Gender |
| `NAME_EDUCATION_TYPE` | Education level |
| `NAME_INCOME_TYPE` | Income source |

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgments

- [SHAP](https://github.com/slundberg/shap) for explainability
- [Home Credit](https://www.kaggle.com/c/home-credit-default-risk) for the dataset
- TensorFlow/Keras team for the deep learning framework

---

<p align="center">
  Made with ❤️ for Explainable AI
</p>
