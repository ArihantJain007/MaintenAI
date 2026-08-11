"""Rule-based maintenance recommendations driven by prediction and SHAP."""

from typing import Any, Dict, List

import pandas as pd


def _append_unique(items: List[str], message: str) -> None:
    if message not in items:
        items.append(message)


def generate_recommendations(
    failure_probability: float,
    inputs: Dict[str, Any],
    local_shap: pd.DataFrame,
) -> List[str]:
    """
    Returns transparent, rule-based maintenance guidance.

    Rules combine failure probability with the strongest local SHAP contributors
    and raw sensor thresholds aligned with the AI4I dataset behavior.
    """
    recommendations: List[str] = []
    top_features = local_shap.head(3)

    if failure_probability >= 0.60:
        _append_unique(
            recommendations,
            "Critical failure risk: schedule immediate maintenance inspection before continued operation.",
        )
    elif failure_probability >= 0.30:
        _append_unique(
            recommendations,
            "Elevated failure risk: increase monitoring frequency and plan service within the next maintenance window.",
        )
    else:
        _append_unique(
            recommendations,
            "Current telemetry indicates normal operating health. Continue routine monitoring.",
        )

    top_positive = local_shap[local_shap["shap_value"] > 0]["feature"].tolist()

    if "Tool wear [min]" in top_positive and inputs["Tool wear [min]"] >= 180:
        _append_unique(
            recommendations,
            "High tool wear is pushing failure risk upward. Inspect wear components and plan replacement.",
        )

    if "Torque [Nm]" in top_positive and inputs["Torque [Nm]"] >= 55:
        _append_unique(
            recommendations,
            "Elevated torque load is a key risk driver. Check mechanical load, belt tension, and motor strain.",
        )

    if "Process temperature [K]" in top_positive and inputs["Process temperature [K]"] >= 311:
        _append_unique(
            recommendations,
            "Process temperature is contributing to higher risk. Verify cooling airflow and heat dissipation.",
        )

    if "Rotational speed [rpm]" in top_positive and inputs["Rotational speed [rpm]"] <= 1400:
        _append_unique(
            recommendations,
            "Lower rotational speed is influencing the prediction. Inspect motor performance and bearing condition.",
        )

    if inputs["Type"] == "H" and failure_probability >= 0.30:
        _append_unique(
            recommendations,
            "High-quality variant under stress: prioritize preventive checks because this variant has less tolerance margin.",
        )

    drivers = ", ".join(top_features["feature"].tolist())
    _append_unique(
        recommendations,
        f"Top local risk drivers for this prediction: {drivers}.",
    )

    return recommendations
