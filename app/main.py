"""
ApplianceGuard AI — Streamlit Predictive Maintenance Dashboard

Loads the existing saved model pipeline and provides local SHAP explanations
for individual telemetry predictions. Does not train or recompute model metrics.
"""

import contextlib
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import src.explainability as ex
import src.train as tr
from app.constants import (
    DEFAULT_INPUT,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_RANGES,
    HEALTHY_PRESET,
    HIGH_RISK_PRESET,
    MODEL_PATH,
    PREDICTION_THRESHOLD,
    XGBOOST_TEST_METRICS,
)
from app.prediction import (
    build_local_shap_dataframe,
    classify_risk,
    run_prediction,
)
from app.recommendations import generate_recommendations


st.set_page_config(
    page_title="ApplianceGuard AI",
    page_icon="🛠️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading saved model pipeline...")
def load_pipeline():
    """Loads the existing serialized model without retraining."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return tr.load_model_pipeline(MODEL_PATH)


@st.cache_resource(show_spinner="Loading SHAP artifacts...")
def load_shap_artifacts():
    """Loads fitted pipeline components for local SHAP explanations."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return ex.load_shap_artifacts(MODEL_PATH)


def apply_preset(preset: dict) -> None:
    for key, value in preset.items():
        st.session_state[f"input_{key}"] = value


def render_sidebar() -> dict:
    st.sidebar.header("Sensor Telemetry")
    st.sidebar.caption("Enter appliance operating conditions for failure prediction.")

    col_a, col_b = st.sidebar.columns(2)
    with col_a:
        if st.button("Healthy preset", use_container_width=True):
            apply_preset(HEALTHY_PRESET)
    with col_b:
        if st.button("High-risk preset", use_container_width=True):
            apply_preset(HIGH_RISK_PRESET)

    inputs = {}
    inputs["Type"] = st.sidebar.selectbox(
        "Type",
        options=["L", "M", "H"],
        index=["L", "M", "H"].index(st.session_state.get("input_Type", DEFAULT_INPUT["Type"])),
        key="input_Type",
        help="Quality variant: L (Low), M (Medium), H (High)",
    )

    for feature, (min_val, max_val) in FEATURE_RANGES.items():
        default = st.session_state.get(f"input_{feature}", DEFAULT_INPUT[feature])
        if feature == "Rotational speed [rpm]":
            inputs[feature] = st.sidebar.slider(
                feature,
                min_value=int(min_val),
                max_value=int(max_val),
                value=int(default),
                key=f"input_{feature}",
            )
        elif feature == "Tool wear [min]":
            inputs[feature] = st.sidebar.slider(
                feature,
                min_value=int(min_val),
                max_value=int(max_val),
                value=int(default),
                key=f"input_{feature}",
            )
        else:
            inputs[feature] = st.sidebar.slider(
                feature,
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(default),
                step=0.1,
                key=f"input_{feature}",
            )

    return inputs


def render_predict_tab(inputs: dict, pipeline, artifacts) -> None:
    result = run_prediction(pipeline, inputs)
    failure_prob = result["failure_probability"]
    risk_tier, risk_color = classify_risk(failure_prob)

    st.subheader("Prediction Result")
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Failure Probability", f"{failure_prob * 100:.2f}%")
    metric_col2.metric("Predicted Status", result["predicted_label"])
    metric_col3.markdown(
        f"<div style='padding-top:8px;'><span style='background:{risk_color};"
        f"color:white;padding:6px 12px;border-radius:6px;font-weight:600;'>"
        f"Risk Tier: {risk_tier}</span></div>",
        unsafe_allow_html=True,
    )

    st.progress(min(max(failure_prob, 0.0), 1.0))
    st.caption(f"Classification threshold: {PREDICTION_THRESHOLD:.1f} (unchanged from training)")

    X_transformed = ex.transform_features(
        artifacts.pipeline,
        result["input_df"],
        artifacts.feature_names,
    )
    shap_values, expected_value = ex.compute_shap_values(artifacts.classifier, X_transformed)
    local_shap = build_local_shap_dataframe(shap_values[0], artifacts.feature_names)

    st.subheader("Local SHAP Explanation")
    st.caption("Feature contributions for this single prediction only.")

    chart_col, table_col = st.columns([1.2, 1])
    with chart_col:
        plot_df = local_shap.sort_values("shap_value")
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#e74c3c" if value > 0 else "#2ecc71" for value in plot_df["shap_value"]]
        ax.barh(plot_df["feature"], plot_df["shap_value"], color=colors)
        ax.axvline(0, color="#666666", linewidth=0.8)
        ax.set_xlabel("SHAP value (impact on failure risk)")
        ax.set_title("Local Feature Contributions")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

        base_value = expected_value
        if isinstance(base_value, (list, tuple, np.ndarray)):
            base_value = np.asarray(base_value).reshape(-1)[-1]

        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=base_value,
            data=X_transformed.iloc[0].values,
            feature_names=artifacts.feature_names,
        )
        waterfall_fig = plt.figure(figsize=(8, 4))
        shap.plots.waterfall(explanation, show=False)
        plt.tight_layout()
        st.pyplot(waterfall_fig, clear_figure=True)

    with table_col:
        st.dataframe(
            local_shap.rename(columns={"feature": "Feature", "shap_value": "SHAP Value"}),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Maintenance Recommendations")
    recommendations = generate_recommendations(failure_prob, inputs, local_shap)
    for item in recommendations:
        st.markdown(f"- {item}")


def render_model_insights_tab() -> None:
    st.subheader("XGBoost Test-Set Performance")
    st.info(
        "These metrics come from the existing Milestone 2 holdout evaluation. "
        "They are displayed as verified results and are not recomputed by this dashboard."
    )

    metrics_df = pd.DataFrame(
        [{"Metric": key, "Value": value} for key, value in XGBOOST_TEST_METRICS.items()]
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.subheader("Model Input Contract")
    st.markdown(
        f"- **Classifier:** XGBoost (saved in `models/model_pipeline.joblib`)\n"
        f"- **Raw features ({len(FEATURE_COLUMNS)}):** {', '.join(FEATURE_COLUMNS)}\n"
        f"- **Transformed model features (8):** One-hot encoded Type + scaled numeric sensors\n"
        f"- **Excluded leakage/ID columns:** {', '.join(EXCLUDED_COLUMNS)}"
    )


def render_about_tab() -> None:
    st.subheader("ApplianceGuard AI")
    st.markdown(
        """
**ApplianceGuard AI** evaluates motor-driven appliance telemetry, predicts failure
probability, explains the current prediction with local SHAP values, and provides
transparent maintenance guidance.

**Dataset:** [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

**What this dashboard does**
- Loads the existing trained pipeline artifact
- Accepts live sensor inputs from the sidebar
- Returns failure probability and maintenance recommendations
- Shows local SHAP explanations for the current input only

**What this dashboard does not do**
- Retrain or modify the saved model
- Recompute global SHAP analysis (see `notebooks/03_shap_explainability.ipynb`)
- Recompute Milestone 2 evaluation metrics
        """
    )


def main() -> None:
    st.title("ApplianceGuard AI")
    st.markdown("Predictive Maintenance & Appliance Health Intelligence")

    if not os.path.exists(MODEL_PATH):
        st.error(f"Model artifact not found at `{MODEL_PATH}`. Train and save the pipeline first.")
        st.stop()

    try:
        pipeline = load_pipeline()
        artifacts = load_shap_artifacts()
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    inputs = render_sidebar()

    tab_predict, tab_insights, tab_about = st.tabs(["Predict", "Model Insights", "About"])

    with tab_predict:
        render_predict_tab(inputs, pipeline, artifacts)

    with tab_insights:
        render_model_insights_tab()

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
