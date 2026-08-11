"""Shared constants for the MaintenAI Streamlit dashboard."""

import os

APP_NAME = "MaintenAI"
APP_SUBTITLE = "AI-Powered Predictive Maintenance & Machine Health Intelligence"
APP_TAGLINE = "Predict machine failures before they happen."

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

TYPE_LABELS = {
    "L": "Low",
    "M": "Medium",
    "H": "High",
}

FEATURE_DISPLAY = {
    "Type": ("Appliance Type", ""),
    "Air temperature [K]": ("Air Temperature", "K"),
    "Process temperature [K]": ("Process Temperature", "K"),
    "Rotational speed [rpm]": ("Rotational Speed", "rpm"),
    "Torque [Nm]": ("Torque", "Nm"),
    "Tool wear [min]": ("Tool Wear", "min"),
}

RISK_COLORS = {
    "Low": "#16a34a",
    "Monitor": "#d97706",
    "Critical": "#dc2626",
}

RISK_ICONS = {
    "Low": "✓",
    "Monitor": "⚠",
    "Critical": "✕",
}

UI_COLORS = {
    "risk_up": "#dc2626",
    "risk_down": "#16a34a",
    "accent": "#2563eb",
    "muted": "#64748b",
}

TECH_STACK = [
    "Python 3.13+",
    "Pandas & NumPy",
    "Scikit-learn",
    "XGBoost",
    "SHAP",
    "Streamlit",
]

GLOBAL_SHAP_REFERENCE = (
    "Global SHAP analysis is documented in `notebooks/03_shap_explainability.ipynb`. "
    "Across the holdout sample, Tool wear, Torque, and Process temperature are "
    "consistently among the strongest transformed-feature contributors."
)
