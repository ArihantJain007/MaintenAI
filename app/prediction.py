"""Prediction helpers for the ApplianceGuard AI dashboard."""

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.constants import FEATURE_COLUMNS, PREDICTION_THRESHOLD, RISK_THRESHOLDS


def build_input_dataframe(inputs: Dict[str, Any]) -> pd.DataFrame:
    """Builds a single-row feature DataFrame in model column order."""
    missing = [col for col in FEATURE_COLUMNS if col not in inputs]
    if missing:
        raise KeyError(f"Missing required input fields: {missing}")

    return pd.DataFrame([{col: inputs[col] for col in FEATURE_COLUMNS}])


def run_prediction(pipeline: Pipeline, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Runs inference on the saved pipeline for one telemetry record."""
    X = build_input_dataframe(inputs)
    failure_prob = float(pipeline.predict_proba(X)[0, 1])
    predicted_class = int(failure_prob >= PREDICTION_THRESHOLD)

    return {
        "failure_probability": failure_prob,
        "predicted_class": predicted_class,
        "predicted_label": "Maintenance Required" if predicted_class == 1 else "Healthy",
        "input_df": X,
    }


def classify_risk(failure_probability: float) -> Tuple[str, str]:
    """Maps failure probability to a risk tier and display color."""
    if failure_probability < RISK_THRESHOLDS["low"]:
        return "Low", "#2ecc71"
    if failure_probability < RISK_THRESHOLDS["monitor"]:
        return "Monitor", "#f39c12"
    return "Critical", "#e74c3c"


def build_local_shap_dataframe(
    shap_values: np.ndarray,
    feature_names: list,
) -> pd.DataFrame:
    """Formats single-row SHAP values for charts and recommendations."""
    values = np.asarray(shap_values).reshape(-1)
    return (
        pd.DataFrame({"feature": feature_names, "shap_value": values})
        .sort_values("shap_value", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )
