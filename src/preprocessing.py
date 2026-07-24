
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

# Define Feature Sets
SELECTED_FEATURES = [
    "TARGET",
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "NAME_FAMILY_STATUS",
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "EXT_SOURCE_2", "EXT_SOURCE_3"
]

CATEGORICAL_COLS = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "NAME_FAMILY_STATUS"
]

NUMERICAL_COLS = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "YEARS_BIRTH", "YEARS_EMPLOYED", "EXT_SOURCE_2", "EXT_SOURCE_3"
]

FEATURE_NAMES = CATEGORICAL_COLS + NUMERICAL_COLS

def preprocess_data(df):
    """
    Initial cleaning and feature engineering.
    """
    df = df[[c for c in SELECTED_FEATURES if c in df.columns]].copy()

    # Drop ID if present
    if "SK_ID_CURR" in df.columns:
        df.drop(columns=["SK_ID_CURR"], inplace=True)

    # Feature Engineering
    # Convert negative DAYS to positive YEARS
    df["YEARS_BIRTH"] = -df["DAYS_BIRTH"] / 365
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365
    # Handle anomalies (365243 is often used for retired/unemployed in this dataset)
    df["YEARS_EMPLOYED"] = df["YEARS_EMPLOYED"].apply(lambda x: x if x > 0 else 0) 

    df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"], inplace=True)
    
    return df

def get_target_and_features(df):
    y = df["TARGET"].copy()
    X_raw = df.drop(columns=["TARGET"]).copy()
    return X_raw, y

def fit_preprocessors(X_raw):
    """
    Fits imputers, label encoders, and scalers.
    Returns the fitted objects and the processed X.
    """
    # 1. Imputation
    imputer_num = SimpleImputer(strategy="median")
    X_raw[NUMERICAL_COLS] = imputer_num.fit_transform(X_raw[NUMERICAL_COLS])

    imputer_cat = SimpleImputer(strategy="most_frequent")
    X_raw[CATEGORICAL_COLS] = imputer_cat.fit_transform(X_raw[CATEGORICAL_COLS])

    # 2. Encoding & Scaling
    X_encoded = X_raw.copy()
    label_encoders = {}

    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
        label_encoders[col] = le

    scaler = StandardScaler()
    X_encoded[NUMERICAL_COLS] = scaler.fit_transform(X_encoded[NUMERICAL_COLS])
    
    X = X_encoded[FEATURE_NAMES].astype(np.float32)
    
    return X, imputer_num, imputer_cat, label_encoders, scaler

def save_preprocessors(scaler, label_encoders, imputer_num, imputer_cat, path="./models"):
    os.makedirs(path, exist_ok=True)
    joblib.dump(scaler, os.path.join(path, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(path, "label_encoders.pkl"))
    joblib.dump(imputer_num, os.path.join(path, "imputer_num.pkl"))
    joblib.dump(imputer_cat, os.path.join(path, "imputer_cat.pkl"))

def preprocess_input(user_input, scaler, label_encoders, imputer_num, imputer_cat):
    """
    Preprocesses a single user input dictionary for inference.
    """
    df = pd.DataFrame([user_input])
    
    # Feature Engineering (Standardized)
    if "DAYS_BIRTH" in df.columns:
        df["YEARS_BIRTH"] = -df["DAYS_BIRTH"] / 365
        df.drop(columns=["DAYS_BIRTH"], inplace=True)
    if "DAYS_EMPLOYED" in df.columns:
        df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365
        df["YEARS_EMPLOYED"] = df["YEARS_EMPLOYED"].apply(lambda x: x if x > 0 else 0)
        df.drop(columns=["DAYS_EMPLOYED"], inplace=True)

    # Ensure all required columns exist (fill with NaN if missing)
    for col in NUMERICAL_COLS + CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Impute Numerical
    df[NUMERICAL_COLS] = imputer_num.transform(df[NUMERICAL_COLS])
    
    # Impute Categorical
    df[CATEGORICAL_COLS] = imputer_cat.transform(df[CATEGORICAL_COLS])

    # Encode
    for col in CATEGORICAL_COLS:
        try:
            df[col] = label_encoders[col].transform(df[col].astype(str))
        except ValueError as e:
            # Handle unseen labels by mapping them to the most frequent known class
            import warnings
            warnings.warn(
                f"Unseen label in column '{col}': {df[col].values}. "
                f"Defaulting to first known class. Original error: {e}"
            )
            df[col] = label_encoders[col].transform(
                [label_encoders[col].classes_[0]]
            )[0]

    # Scale
    df[NUMERICAL_COLS] = scaler.transform(df[NUMERICAL_COLS])
    
    return df[FEATURE_NAMES].astype(np.float32).values
