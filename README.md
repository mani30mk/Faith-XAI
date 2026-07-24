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
| **Risk Prediction** | Binary classification (Low/High Risk) with probability scores |
| **Key Drivers** | Top 5 features influencing each decision with impact direction |
| **Trust Assessment** | Faithfulness (deletion AUC) and Robustness (sensitivity) metrics |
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
# Train model + run inference examples (first run downloads ~166MB dataset)
python main.py

# Start web server
python app.py
```

Open **http://localhost:5000** in your browser.

---

## 📁 Project Structure

```
FAITH-XAI/
├── app.py                  # Flask web server
├── main.py                 # CLI entry point (training + inference)
├── requirements.txt        # Python dependencies
│
├── src/                    # Core modules
│   ├── __init__.py
│   ├── data_loader.py      # Dataset loading
│   ├── preprocessing.py    # Feature engineering & encoding
│   ├── model.py            # Neural network architecture
│   ├── xai_engine.py       # SHAP, deletion/insertion curves
│   ├── report.py           # Audit report generation
│   └── inference.py        # Prediction orchestration
│
├── models/                 # Saved artifacts
│   ├── black_box_loan_model.keras
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   └── imputer_*.pkl
│
├── templates/              # HTML templates
│   └── index.html
│
└── static/                 # Frontend assets
    ├── css/style.css
    └── js/main.js
```

---

## 🧠 How It Works

### 1. Model Training
A feedforward neural network is trained on the Home Credit dataset to predict loan default probability.

### 2. SHAP Explanations
[SHAP (SHapley Additive exPlanations)](https://github.com/slundberg/shap) computes feature importance for each prediction.

### 3. Trust Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Faithfulness** | Deletion AUC | How much prediction changes when important features are removed |
| **Robustness** | Sensitivity | Stability of explanations under small input perturbations |
| **Trust Score** | (F + R) / 2 | Combined trustworthiness metric |

### 4. Counterfactuals
For high-risk predictions, the system suggests minimal changes (e.g., reduce loan amount) to achieve a favorable outcome.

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
