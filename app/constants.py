"""Shared constants for the ApplianceGuard AI Streamlit dashboard."""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model_pipeline.joblib")

PREDICTION_THRESHOLD = 0.5

RISK_THRESHOLDS = {
    "low": 0.30,
    "monitor": 0.60,
}

XGBOOST_TEST_METRICS = {
    "Precision": 0.7123,
    "Recall": 0.7647,
    "F1-Score": 0.7376,
    "ROC-AUC": 0.9651,
    "PR-AUC": 0.8283,
}

FEATURE_RANGES = {
    "Air temperature [K]": (295.3, 304.5),
    "Process temperature [K]": (305.7, 313.8),
    "Rotational speed [rpm]": (1168, 2886),
    "Torque [Nm]": (3.8, 76.6),
    "Tool wear [min]": (0, 253),
}

DEFAULT_INPUT = {
    "Type": "L",
    "Air temperature [K]": 301.2,
    "Process temperature [K]": 311.5,
    "Rotational speed [rpm]": 1320,
    "Torque [Nm]": 68.4,
    "Tool wear [min]": 215,
}

HEALTHY_PRESET = {
    "Type": "M",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100,
}

HIGH_RISK_PRESET = DEFAULT_INPUT.copy()

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

EXCLUDED_COLUMNS = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]
