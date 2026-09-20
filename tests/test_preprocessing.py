"""
tests/test_preprocessing.py
Tests for data preprocessing, leakage prevention, unseen category fallback, and scaler reuse.
"""
import numpy as np
import pandas as pd
from src.preprocessing import (
    FEATURE_NAMES, CATEGORICAL_COLS, NUMERICAL_COLS,
    fit_preprocessors, transform_data, preprocess_input
)

def create_synthetic_raw_data(n=60):
    np.random.seed(42)
    return pd.DataFrame({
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

def test_preprocessing_leakage_and_scaler_reuse():
    df = create_synthetic_raw_data(100)
    train_raw = df.iloc[:80].copy()
    test_raw = df.iloc[80:].copy()

    # Fit exclusively on training data
    X_train, imp_num, imp_cat, encoders, scaler = fit_preprocessors(train_raw)
    assert X_train.shape == (80, 15)
    assert list(X_train.columns) == FEATURE_NAMES

    # Transform test data using the fitted objects without refitting
    X_test = transform_data(test_raw, imp_num, imp_cat, encoders, scaler)
    assert X_test.shape == (20, 15)
    assert list(X_test.columns) == FEATURE_NAMES

    # Assert preprocess_input on a training row matches transform_data output
    sample_row = train_raw.iloc[0].to_dict()
    x_input = preprocess_input(sample_row, scaler, encoders, imp_num, imp_cat)
    assert np.allclose(x_input[0], X_train.iloc[0].values, atol=1e-5)

def test_unseen_category_mode_fallback():
    df = create_synthetic_raw_data(50)
    X_train, imp_num, imp_cat, encoders, scaler = fit_preprocessors(df)

    test_unseen = df.iloc[:5].copy()
    test_unseen.loc[test_unseen.index[0], "NAME_EDUCATION_TYPE"] = "BrandNewDegreeUnknown"

    X_transformed = transform_data(test_unseen, imp_num, imp_cat, encoders, scaler)
    assert len(X_transformed) == 5
    assert not X_transformed.isna().any().any()
