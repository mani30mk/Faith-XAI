# 🔮 FAITH-XAI

### Explainable AI for Fair & Trustworthy Loan Risk Assessment

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.0+-orange?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Flask-Web_App-green?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/SHAP-XAI-purple?style=for-the-badge" alt="SHAP">
</p>

---

## 📖 Overview

**FAITH-XAI** is an Explainable Artificial Intelligence (XAI) system designed for transparent and trustworthy loan risk assessment. It combines deep learning with state-of-the-art explanation techniques to provide:

- 🎯 **Accurate Predictions** — Neural network model for loan default risk
- 🔍 **Transparent Explanations** — SHAP-based feature importance analysis
- 🛡️ **Trust Metrics** — Faithfulness and robustness scores for explanations
- 💡 **Actionable Insights** — Counterfactual suggestions to improve outcomes

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Risk Prediction** | Binary classification (Low/High Risk) with probability scores at threshold 0.55 |
| **Key Drivers** | Top 5 features influencing each decision with impact direction |
| **Trust Assessment** | Faithfulness (vs random baseline) and Robustness (scale-free rank correlation) |
| **Counterfactuals** | Actionable changes to flip high-risk decisions |
| **Interactive UI** | Modern dark-themed web dashboard |

---

## 🖥️ Screenshots

### Input Form
Clean, organized form for entering loan application details.

### Results Dashboard
```
┌─────────────────────────────────────────────────┐
│  ✓  LOW RISK                                    │
│      Risk Probability: 9.87%                    │
├─────────────────────────────────────────────────┤
│  📊 Key Drivers          │  🛡️ Trust Assessment │
│  ─────────────────────   │  ───────────────────  │
│  Education      ↓ 0.0172 │      ┌─────┐         │
│  Gender         ↑ 0.0144 │      │0.97 │         │
│  Goods Price    ↑ 0.0118 │      └─────┘         │
│  Income Type    ↑ 0.0090 │    HIGH TRUST        │
│  Owns Car       ↑ 0.0078 │                      │
├─────────────────────────────────────────────────┤
│  💡 Actionability        │  📝 Explanation      │
│  ✓ No actions needed     │  The model analyzed  │
│    (Already Low Risk)    │  all input features  │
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

## 🏗️ Architecture & Data Flow

```mermaid
graph TD
    A["application_train.csv<br/>(307,511 rows × 122 cols)"] -->|data_loader.py| B["Cleaned 15 Features<br/>(DAYS engineered to YEARS)"]
    B -->|"train_test_split(80/20, stratify)"| C["Train Raw & Test Raw"]
    C -->|"fit_preprocessors(Train Raw)"| D["Fitted Imputers, Encoders, Scaler"]
    D -->|"transform_data(Test Raw)"| E["X_train / X_test (float32)"]
    E -->|"train_model(class_weight, EarlyStopping)"| F["models/black_box_loan_model.keras<br/>AUC-ROC: 0.7426"]
    
    subgraph "Inference & Explanation Service (app.py)"
        G["User Input JSON"] -->|"POST /predict & POST /explain"| H["preprocess_input()"]
        H -->|"model.predict(verbose=0)"| I["Risk Probability (Threshold = 0.55)"]
        I --> J["SHAP KernelExplainer (nsamples=200)"]
        J --> K["Deletion Curve AUC vs Random (Faithfulness v2)"]
        J --> L["Rank-Correlation Stability (Robustness v2)"]
        K & L --> M["Trust Score & Classification"]
        I -->|"High Risk Decision"| N["Bounded Counterfactuals<br/>(Dependent fields co-scaled)"]
    end
```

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

## 📈 Model Performance & Threshold Optimization

Evaluated on 61,503 held-out test applicants from `application_train.csv`:

| Metric | Cost-Optimal ($\tau = 0.55$) | Standard ($\tau = 0.50$) | Legacy ($\tau = 0.15$) |
|---|---|---|---|
| **Precision** | **0.1734** | 0.1545 | 0.0845 |
| **Recall (Default Detection)** | **62.09%** (3,083 / 4,965) | 69.55% (3,453 / 4,965) | 98.89% (4,910 / 4,965) |
| **F1 Score** | **0.2711** | 0.2529 | 0.1557 |
| **False Positives (False Alarms)** | **14,697** | 18,894 | 53,183 |
| **False Negatives (Missed Defaults)** | 1,882 | 1,512 | 55 |
| **Total Expected Cost ($10 \cdot \text{FN} + 1 \cdot \text{FP}$)** | **33,517** (Minimum) | 34,014 | 53,733 |
| **Global AUC-ROC / PR-AUC** | **0.7426 / 0.2284** | 0.7426 / 0.2284 | 0.7426 / 0.2284 |

> [!NOTE]
> **Threshold Selection ($\tau = 0.55$):** Selected via a 3-way split validation-set cost sweep (64% train / 16% val / 20% test). While $\tau = 0.15$ achieves near-perfect recall, it flags over 86% of all legitimate applicants as defaulters (53,183 false alarms). The cost-optimal threshold $\tau = 0.55$ cuts false alarms by **72.4%** while drastically reducing total expected financial loss.

---

## 🧠 Explainability & Trust Metrics (v2 Framework)

| Metric | Formulation | Purpose |
|---|---|---|
| **Faithfulness (v2)** | $\frac{\text{AUC}_{\text{random}} - \text{AUC}_{\text{shap}}}{\text{AUC}_{\text{random}}}$ | Measures explanation fidelity relative to an uninformative random ablation baseline |
| **Robustness (v2)** | $\frac{\min(\text{Spearman Rank Corr})}{\text{Noise Ceiling}}$ | Scale-free rank stability under numerical perturbation ($\sigma=0.01$), normalized by explainer sampling noise |
| **Trust Score (v2)** | $0.5 \cdot \text{Faithfulness} + 0.5 \cdot \text{Robustness}$ | Unified trust index: **HIGH** ($\ge 0.80$), **MEDIUM** ($\ge 0.60$), **LOW** ($< 0.60$) |
| **Counterfactuals** | Income $\uparrow$ (+50% cap) & Credit $\downarrow$ (-50% cap) | Actionable advice flipping High Risk to Low Risk while co-scaling dependent loan terms |

---

## 🛠️ Tech Stack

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
