"""
Preprocessing utilities for Telco Customer Churn dataset.
Used by both train.py (fit_and_transform) and backend (transform_from_saved).
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column definitions – single source of truth shared by train + backend
# ---------------------------------------------------------------------------

# Columns to drop (non-predictive identifiers)
DROP_COLS = ["customerID"]

# Binary categorical columns → LabelEncoder
BINARY_COLS = [
    "gender", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "Churn",
]

# Multi-class categorical columns → One-Hot Encoding
MULTICLASS_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod",
]

# Numerical columns to scale
NUMERICAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

TARGET_COL = "Churn"


# ---------------------------------------------------------------------------
# Training-time: fit encoders & scaler, then transform
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV or Excel data file."""
    if filepath.endswith(".xlsx") or filepath.endswith(".xls"):
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath)
    logger.info("Loaded %d rows × %d cols from %s", *df.shape, filepath)
    return df


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Initial cleaning: drop IDs, fix types, impute missing values."""
    df = df.copy()

    # Drop non-predictive columns
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # TotalCharges may contain spaces → coerce to float, then fill with median
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    median_tc = df["TotalCharges"].median()
    df["TotalCharges"].fillna(median_tc, inplace=True)
    logger.info("TotalCharges: %d NaN(s) filled with median=%.2f",
                df["TotalCharges"].isna().sum(), median_tc)

    # SeniorCitizen is already 0/1 in the Kaggle dataset
    # Encode binary target: Yes → 1, No → 0
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)

    return df


def fit_and_transform(df: pd.DataFrame):
    """
    Fit label encoders + scaler on df, then transform in-place.
    Returns (X, y, label_encoders dict, scaler, feature_names list).
    """
    df = clean_raw(df)

    label_encoders: dict[str, LabelEncoder] = {}

    # 1. Label-encode binary categoricals (excluding Churn which is the target)
    binary_feature_cols = [c for c in BINARY_COLS if c != TARGET_COL and c in df.columns]
    for col in binary_feature_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        logger.debug("LabelEncoded: %s → classes=%s", col, le.classes_.tolist())

    # 2. One-hot encode multi-class categoricals
    existing_multi = [c for c in MULTICLASS_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=existing_multi, drop_first=False)
    logger.info("After OHE: %d columns", df.shape[1])

    # 3. Separate features / target
    y = df[TARGET_COL].values
    X = df.drop(columns=[TARGET_COL])

    # 4. Scale numerical features (in-place on X)
    scaler = StandardScaler()
    num_cols_present = [c for c in NUMERICAL_COLS if c in X.columns]
    X[num_cols_present] = scaler.fit_transform(X[num_cols_present])

    feature_names = X.columns.tolist()
    logger.info("Final feature count: %d", len(feature_names))

    return X.values, y, label_encoders, scaler, feature_names


# ---------------------------------------------------------------------------
# Inference-time: apply saved encoders & scaler to a single customer dict
# ---------------------------------------------------------------------------

def transform_single(customer: dict,
                     label_encoders: dict,
                     scaler: StandardScaler,
                     feature_names: list[str]) -> np.ndarray:
    """
    Transform a single customer record (dict) into the model input vector.
    Applies the same steps as fit_and_transform but uses pre-fitted objects.
    """
    df = pd.DataFrame([customer])

    # Drop IDs if accidentally passed
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Fix TotalCharges type
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Label-encode binary columns
    for col, le in label_encoders.items():
        if col in df.columns:
            # Handle unseen labels gracefully
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda v: v if v in known else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    # One-hot encode multi-class columns
    existing_multi = [c for c in MULTICLASS_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=existing_multi, drop_first=False)

    # Align columns to training feature set (add missing OHE cols as 0)
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]  # enforce column order

    # Scale numericals
    num_cols_present = [c for c in NUMERICAL_COLS if c in df.columns]
    df[num_cols_present] = scaler.transform(df[num_cols_present])

    return df.values
