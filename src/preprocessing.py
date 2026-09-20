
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
    Fits imputers, label encoders, and scalers strictly on training data.
    Returns the fitted objects and the processed X.
    """
    X_train = X_raw.copy()
    
    # 1. Imputation
    imputer_num = SimpleImputer(strategy="median")
    X_train[NUMERICAL_COLS] = imputer_num.fit_transform(X_train[NUMERICAL_COLS])

    imputer_cat = SimpleImputer(strategy="most_frequent")
    X_train[CATEGORICAL_COLS] = imputer_cat.fit_transform(X_train[CATEGORICAL_COLS])

    # 2. Encoding & Scaling
    label_encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        label_encoders[col] = le

    scaler = StandardScaler()
    X_train[NUMERICAL_COLS] = scaler.fit_transform(X_train[NUMERICAL_COLS])
    
    X = X_train[FEATURE_NAMES].astype(np.float32)
    return X, imputer_num, imputer_cat, label_encoders, scaler

def transform_data(X_raw, imputer_num, imputer_cat, label_encoders, scaler):
    """
    Transforms raw features using already-fitted preprocessors without refitting,
    preventing data leakage on validation/test/inference sets.
    """
    import warnings
    df = X_raw.copy()

    # Ensure all required columns exist (fill missing with NaN)
    for col in NUMERICAL_COLS + CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # 1. Imputation
    df[NUMERICAL_COLS] = imputer_num.transform(df[NUMERICAL_COLS])
    df[CATEGORICAL_COLS] = imputer_cat.transform(df[CATEGORICAL_COLS])

    # Most frequent classes from imputer_cat for unseen category fallback
    most_frequent_map = {
        col: str(stat) for col, stat in zip(CATEGORICAL_COLS, imputer_cat.statistics_)
    }

    # 2. Encoding
    for col in CATEGORICAL_COLS:
        le = label_encoders[col]
        known_classes = set(le.classes_)
        # Map unseen labels to most frequent class
        mode_val = most_frequent_map.get(col, le.classes_[0])
        col_vals = df[col].astype(str).values
        sanitized_vals = []
        for v in col_vals:
            if v in known_classes:
                sanitized_vals.append(v)
            else:
                warnings.warn(
                    f"Unseen label in column '{col}': '{v}'. "
                    f"Defaulting to most frequent known class '{mode_val}'."
                )
                sanitized_vals.append(mode_val)
        df[col] = le.transform(sanitized_vals)

    # 3. Scaling
    df[NUMERICAL_COLS] = scaler.transform(df[NUMERICAL_COLS])

    return df[FEATURE_NAMES].astype(np.float32)

def save_preprocessors(scaler, label_encoders, imputer_num, imputer_cat, path="./models"):
    os.makedirs(path, exist_ok=True)
    joblib.dump(scaler, os.path.join(path, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(path, "label_encoders.pkl"))
    joblib.dump(imputer_num, os.path.join(path, "imputer_num.pkl"))
    joblib.dump(imputer_cat, os.path.join(path, "imputer_cat.pkl"))

def load_preprocessors(path="./models"):
    scaler = joblib.load(os.path.join(path, "scaler.pkl"))
    label_encoders = joblib.load(os.path.join(path, "label_encoders.pkl"))
    imputer_num = joblib.load(os.path.join(path, "imputer_num.pkl"))
    imputer_cat = joblib.load(os.path.join(path, "imputer_cat.pkl"))
    return scaler, label_encoders, imputer_num, imputer_cat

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

    transformed_df = transform_data(df, imputer_num, imputer_cat, label_encoders, scaler)
    return transformed_df.values

