"""Rule-based maintenance recommendations driven by prediction and SHAP."""

from typing import Any, Dict, List, Tuple

import pandas as pd


def _append_unique(items: List[str], message: str) -> None:
    if message not in items:
        items.append(message)


def _append_action_unique(items: List[Tuple[str, str]], title: str, detail: str) -> None:
    entry = (title, detail)
    if entry not in items:
        items.append(entry)


def _type_shap_features(local_shap: pd.DataFrame) -> List[str]:
    return [feature for feature in local_shap["feature"].tolist() if feature.startswith("Type")]


def _top_positive_features(local_shap: pd.DataFrame) -> List[str]:
    return local_shap[local_shap["shap_value"] > 0]["feature"].tolist()


def _collect_recommendation_entries(
    failure_probability: float,
    inputs: Dict[str, Any],
    local_shap: pd.DataFrame,
) -> List[Tuple[str, str]]:
    """Builds structured recommendation entries using existing rule logic."""
    entries: List[Tuple[str, str]] = []
    top_features = local_shap.head(3)
    top_positive = _top_positive_features(local_shap)

    if failure_probability >= 0.60:
        _append_action_unique(
            entries,
            "Schedule immediate inspection",
            "Critical failure risk detected. Inspect equipment before continued operation.",
        )
    elif failure_probability >= 0.30:
        _append_action_unique(
            entries,
            "Increase monitoring frequency",
            "Elevated failure risk. Plan service within the next maintenance window.",
        )
    else:
        _append_action_unique(
            entries,
            "Continue routine monitoring",
            "Current telemetry indicates normal operating health.",
        )

    if "Tool wear [min]" in top_positive and inputs["Tool wear [min]"] >= 180:
        _append_action_unique(
            entries,
            "Inspect wear components",
            "Tool wear is elevated and contributing to predicted failure risk.",
        )

    if "Torque [Nm]" in top_positive and inputs["Torque [Nm]"] >= 55:
        _append_action_unique(
            entries,
            "Check mechanical loading",
            "Torque is contributing significantly to predicted failure risk. "
            "Review belt tension, load, and motor strain.",
        )

    if "Process temperature [K]" in top_positive and inputs["Process temperature [K]"] >= 311:
        _append_action_unique(
            entries,
            "Verify cooling performance",
            "Process temperature is contributing to higher risk. Check airflow and heat dissipation.",
        )

    if "Rotational speed [rpm]" in top_positive and inputs["Rotational speed [rpm]"] <= 1400:
        _append_action_unique(
            entries,
            "Inspect motor and bearings",
            "Lower rotational speed is influencing the prediction. Review motor performance.",
        )

    if inputs["Type"] == "H" and failure_probability >= 0.30:
        _append_action_unique(
            entries,
            "Prioritize preventive checks",
            "High-quality variant under stress has less tolerance margin.",
        )

    drivers = ", ".join(top_features["feature"].tolist())
    _append_action_unique(
        entries,
        "Review top risk drivers",
        f"Top local contributors for this prediction: {drivers}.",
    )

    return entries


def _collect_action_entries(
    failure_probability: float,
    inputs: Dict[str, Any],
    local_shap: pd.DataFrame,
) -> List[Tuple[str, str]]:
    """Builds concrete, stakeholder-facing maintenance actions for the UI."""
    entries: List[Tuple[str, str]] = []
    top_positive = _top_positive_features(local_shap)
    type_features = set(_type_shap_features(local_shap))
    type_increasing_risk = bool(type_features & set(top_positive))

    if failure_probability >= 0.60:
        _append_action_unique(
            entries,
            "Schedule immediate maintenance review",
            f"Failure probability is {failure_probability * 100:.1f}%. "
            "Pause non-essential operation and inspect the unit before continued use.",
        )
    elif failure_probability >= 0.30:
        _append_action_unique(
            entries,
            "Plan service in the next maintenance window",
            f"Failure probability is {failure_probability * 100:.1f}%. "
            "Increase inspection frequency and prepare corrective maintenance.",
        )

    if "Tool wear [min]" in top_positive and inputs["Tool wear [min]"] >= 180:
        _append_action_unique(
            entries,
            "Inspect wear-related components",
            f"Tool wear is {inputs['Tool wear [min]']} min and is increasing predicted failure risk. "
            "Inspect wear parts and consider scheduled replacement.",
        )

    if "Torque [Nm]" in top_positive and inputs["Torque [Nm]"] >= 55:
        _append_action_unique(
            entries,
            "Inspect load and mechanical stress",
            f"Torque is {inputs['Torque [Nm]']:.1f} Nm and is a top risk driver. "
            "Check belt tension, mechanical load, and motor strain.",
        )

    if "Rotational speed [rpm]" in top_positive and inputs["Rotational speed [rpm]"] <= 1400:
        _append_action_unique(
            entries,
            "Inspect motor and bearing operation",
            f"Rotational speed is {inputs['Rotational speed [rpm]']} rpm and is influencing risk upward. "
            "Review motor output, alignment, and bearing condition.",
        )

    process_hot = inputs["Process temperature [K]"] >= 311
    air_hot = inputs["Air temperature [K]"] >= 301
    thermal_positive = (
        "Process temperature [K]" in top_positive or "Air temperature [K]" in top_positive
    )
    if thermal_positive and (process_hot or air_hot):
        _append_action_unique(
            entries,
            "Inspect cooling and thermal conditions",
            "Process or air temperature is contributing to higher risk. "
            "Verify airflow, heat dissipation, and ambient cooling.",
        )

    if type_increasing_risk and failure_probability >= 0.30:
        _append_action_unique(
            entries,
            "Review appliance variant operating margin",
            f"Type {inputs['Type']} ({'Low' if inputs['Type'] == 'L' else 'Medium' if inputs['Type'] == 'M' else 'High'} quality) "
            "is contributing to elevated risk under current stress conditions.",
        )

    if not entries:
        _append_action_unique(
            entries,
            "No immediate maintenance action required",
            "Current telemetry indicates normal operating health. Continue routine monitoring.",
        )

    return entries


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
    entries = _collect_recommendation_entries(failure_probability, inputs, local_shap)
    messages: List[str] = []

    legacy_map = {
        "Schedule immediate inspection": (
            "Critical failure risk: schedule immediate maintenance inspection before continued operation."
        ),
        "Increase monitoring frequency": (
            "Elevated failure risk: increase monitoring frequency and plan service within the next maintenance window."
        ),
        "Continue routine monitoring": (
            "Current telemetry indicates normal operating health. Continue routine monitoring."
        ),
        "Inspect wear components": (
            "High tool wear is pushing failure risk upward. Inspect wear components and plan replacement."
        ),
        "Check mechanical loading": (
            "Elevated torque load is a key risk driver. Check mechanical load, belt tension, and motor strain."
        ),
        "Verify cooling performance": (
            "Process temperature is contributing to higher risk. Verify cooling airflow and heat dissipation."
        ),
        "Inspect motor and bearings": (
            "Lower rotational speed is influencing the prediction. Inspect motor performance and bearing condition."
        ),
        "Prioritize preventive checks": (
            "High-quality variant under stress: prioritize preventive checks because this variant has less tolerance margin."
        ),
    }

    for title, detail in entries:
        if title in legacy_map:
            _append_unique(messages, legacy_map[title])
        elif title == "Review top risk drivers":
            _append_unique(messages, f"Top local risk drivers for this prediction: {detail.split(': ', 1)[-1]}.")
        else:
            _append_unique(messages, f"{title}: {detail}")

    return messages


def build_action_items(
    failure_probability: float,
    inputs: Dict[str, Any],
    local_shap: pd.DataFrame,
) -> List[Dict[str, str]]:
    """Returns structured action items for dashboard display."""
    return [
        {"title": title, "detail": detail}
        for title, detail in _collect_action_entries(failure_probability, inputs, local_shap)
    ]
