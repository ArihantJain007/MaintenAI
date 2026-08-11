"""
Preprocessing Module for ApplianceGuard AI
Defines feature specifications, target extraction, and scikit-learn ColumnTransformer pipelines.
"""

from typing import Tuple, List
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Explicit Feature & Target Definitions
TARGET_COLUMN: str = "Machine failure"

EXCLUDED_COLUMNS: List[str] = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

CATEGORICAL_FEATURES: List[str] = ["Type"]

NUMERICAL_FEATURES: List[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

FEATURE_COLUMNS: List[str] = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extracts features (X) and target (y) from the raw dataset, ensuring
    identifier columns and failure-mode leakage columns are removed.

    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset DataFrame.

    Returns:
    --------
    Tuple[pd.DataFrame, pd.Series]
        (X, y) tuple where X contains specified 6 features and y contains binary target.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a valid Pandas DataFrame.")

    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in DataFrame.")

    # Extract target
    y = df[TARGET_COLUMN].copy()

    # Drop target, identifiers, and leakage columns
    drop_cols = [c for c in EXCLUDED_COLUMNS + [TARGET_COLUMN] if c in df.columns]
    X = df.drop(columns=drop_cols).copy()

    # Verify expected feature columns exist
    missing_features = [col for col in FEATURE_COLUMNS if col not in X.columns]
    if missing_features:
        raise KeyError(f"Missing required feature columns in DataFrame: {missing_features}")

    # Retain only explicit feature columns in order
    X = X[FEATURE_COLUMNS].copy()

    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Constructs a ColumnTransformer preprocessing pipeline.

    Numerical features are scaled using StandardScaler.
    Categorical feature ('Type') is encoded using OneHotEncoder(handle_unknown='ignore').

    Returns:
    --------
    ColumnTransformer
        Unfitted scikit-learn ColumnTransformer instance.
    """
    numerical_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, NUMERICAL_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )

    return preprocessor
