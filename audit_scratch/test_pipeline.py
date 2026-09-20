"""
audit_scratch/test_pipeline.py
Unit and integration test script for pipeline verification.
"""
import sys
import os
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import (
    FEATURE_NAMES, NUMERICAL_COLS, CATEGORICAL_COLS,
    fit_preprocessors, transform_data, preprocess_input,
    save_preprocessors, load_preprocessors
)

class TestPipelineFixes(unittest.TestCase):
    
    def setUp(self):
        # Create synthetic raw DataFrame with all 15 features
        np.random.seed(42)
        n = 100
        self.raw_df = pd.DataFrame({
            "NAME_CONTRACT_TYPE": np.random.choice(["Cash loans", "Revolving loans"], n),
            "CODE_GENDER": np.random.choice(["M", "F"], n),
            "FLAG_OWN_CAR": np.random.choice(["Y", "N"], n),
            "FLAG_OWN_REALTY": np.random.choice(["Y", "N"], n),
            "NAME_EDUCATION_TYPE": np.random.choice(["Higher education", "Secondary / secondary special"], n),
            "NAME_INCOME_TYPE": np.random.choice(["Working", "Commercial associate"], n),
            "NAME_FAMILY_STATUS": np.random.choice(["Married", "Single / not married"], n),
            "AMT_INCOME_TOTAL": np.random.uniform(50000, 300000, n),
            "AMT_CREDIT": np.random.uniform(100000, 1000000, n),
            "AMT_ANNUITY": np.random.uniform(10000, 50000, n),
            "AMT_GOODS_PRICE": np.random.uniform(100000, 900000, n),
            "YEARS_BIRTH": np.random.uniform(25, 60, n),
            "YEARS_EMPLOYED": np.random.uniform(1, 20, n),
            "EXT_SOURCE_2": np.random.uniform(0.1, 0.9, n),
            "EXT_SOURCE_3": np.random.uniform(0.1, 0.9, n),
        })

    def test_preprocessing_no_leakage(self):
        train_df = self.raw_df.iloc[:80].copy()
        test_df = self.raw_df.iloc[80:].copy()

        # Fit strictly on train
        X_train, imp_num, imp_cat, encoders, scaler = fit_preprocessors(train_df)
        self.assertEqual(X_train.shape, (80, 15))
        self.assertListEqual(list(X_train.columns), FEATURE_NAMES)

        # Transform test without refitting
        X_test = transform_data(test_df, imp_num, imp_cat, encoders, scaler)
        self.assertEqual(X_test.shape, (20, 15))
        self.assertListEqual(list(X_test.columns), FEATURE_NAMES)

    def test_unseen_category_fallback(self):
        train_df = self.raw_df.iloc[:80].copy()
        X_train, imp_num, imp_cat, encoders, scaler = fit_preprocessors(train_df)

        # Create input with unseen category
        test_unseen = self.raw_df.iloc[80:85].copy()
        test_unseen.loc[test_unseen.index[0], "NAME_INCOME_TYPE"] = "UnseenIncomeType123"

        # Should not throw ValueError; should fall back to most frequent class
        X_transformed = transform_data(test_unseen, imp_num, imp_cat, encoders, scaler)
        self.assertEqual(len(X_transformed), 5)

    def test_preprocess_input_dict(self):
        train_df = self.raw_df.iloc[:80].copy()
        X_train, imp_num, imp_cat, encoders, scaler = fit_preprocessors(train_df)

        sample_input = {
            "NAME_CONTRACT_TYPE": "Cash loans",
            "CODE_GENDER": "M",
            "FLAG_OWN_CAR": "N",
            "FLAG_OWN_REALTY": "Y",
            "NAME_EDUCATION_TYPE": "Higher education",
            "NAME_INCOME_TYPE": "Working",
            "NAME_FAMILY_STATUS": "Married",
            "AMT_INCOME_TOTAL": 150000,
            "AMT_CREDIT": 400000,
            "AMT_ANNUITY": 20000,
            "AMT_GOODS_PRICE": 350000,
            "DAYS_BIRTH": -14600,
            "DAYS_EMPLOYED": -1825,
            "EXT_SOURCE_2": 0.6,
            "EXT_SOURCE_3": 0.5
        }
        x = preprocess_input(sample_input, scaler, encoders, imp_num, imp_cat)
        self.assertEqual(x.shape, (1, 15))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_feedback_persistence(self):
        from app import app
        client = app.test_client()
        res = client.post('/feedback', json={
            "trust": 5,
            "understanding": 4,
            "actionability": 4
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertAlmostEqual(data["quality_score"], 4.33, places=1)
        self.assertTrue(os.path.exists("./models/feedback_log.jsonl"))

    def test_model_training_with_class_weight(self):
        from src.model import build_model, train_model
        # 100 samples, 15 features, imbalanced (10 positive, 90 negative)
        X = np.random.randn(100, 15).astype(np.float32)
        y = np.array([1]*10 + [0]*90)
        
        model = build_model(15)
        history, X_train, X_test, y_train, y_test = train_model(
            model, X, y, epochs=2, batch_size=32, use_class_weight=True
        )
        self.assertEqual(len(X_train), 80)
        self.assertEqual(len(X_test), 20)
        preds = model.predict(X_test[:5], verbose=0)
        self.assertEqual(preds.shape, (5, 1))

    def test_xai_sensitivity_and_deletion(self):
        import shap
        from src.model import build_model
        from src.xai_engine import compute_sensitivity, deletion_curve, compute_trust_score

        model = build_model(15)
        background = np.random.randn(20, 15).astype(np.float32)
        def model_predict(x):
            return model.predict(x, verbose=0).reshape(-1)
        
        explainer = shap.KernelExplainer(model_predict, background)
        x = np.random.randn(1, 15).astype(np.float32)
        
        # Test sensitivity with explicit nsamples and seed
        sens = compute_sensitivity(model, explainer, x, runs=2, nsamples=50, random_seed=42)
        self.assertIsInstance(sens, float)
        self.assertGreaterEqual(sens, 0.0)

        # Test deletion curve
        bg_mean = np.mean(background, axis=0)
        scores = deletion_curve(model, x, FEATURE_NAMES[:5], bg_mean)
        self.assertEqual(len(scores), 5)

        # Test trust score
        trust = compute_trust_score(auc_del=0.1, sensitivity=sens)
        self.assertIn("trust_score", trust)
        self.assertIn(trust["trust_label"], ["HIGH TRUST", "MEDIUM TRUST", "LOW TRUST"])

if __name__ == '__main__':
    unittest.main()

