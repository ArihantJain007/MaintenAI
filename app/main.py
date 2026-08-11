"""
MaintenAI — Streamlit Predictive Maintenance Dashboard

Loads the existing saved model pipeline and provides local SHAP explanations
for individual telemetry predictions. Does not train or recompute model metrics.
"""

import contextlib
import io
import os
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import src.explainability as ex
import src.train as tr
from app.constants import (
    APP_NAME,
    APP_TAGLINE,
    DEFAULT_INPUT,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    GLOBAL_SHAP_REFERENCE,
    HEALTHY_PRESET,
    HIGH_RISK_PRESET,
    MODEL_PATH,
    PREDICTION_THRESHOLD,
    RISK_COLORS,
    TECH_STACK,
    TYPE_LABELS,
    XGBOOST_TEST_METRICS,
)
from app.prediction import (
    build_local_shap_dataframe,
    classify_risk,
    run_prediction,
)
from app.recommendations import build_action_items
from app.ui import (
    aggregate_shap_for_stakeholders,
    build_shap_insight,
    inject_custom_css,
    render_about_section,
    render_action_items,
    render_health_status_card,
    render_input_group,
    render_page_header,
    render_performance_cards,
    render_shap_contribution_chart,
    render_shap_ranking_table,
    render_shap_waterfall,
    render_sidebar,
    render_slider_input,
)


st.set_page_config(
    page_title=APP_NAME,
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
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


def render_preset_controls(location: str) -> None:
    """Renders quick preset buttons in sidebar or main area."""
    if location == "sidebar":
        col_a, col_b = st.sidebar.columns(2)
    else:
        col_a, col_b = st.columns(2)

    with col_a:
        if st.button("Healthy Baseline", use_container_width=True, key=f"preset_healthy_{location}"):
            apply_preset(HEALTHY_PRESET)
            st.rerun()
    with col_b:
        if st.button("High-Risk Sample", use_container_width=True, key=f"preset_high_{location}"):
            apply_preset(HIGH_RISK_PRESET)
            st.rerun()


def render_operating_conditions() -> dict:
    st.markdown("### Operating Conditions", help=None)
    st.caption("Configure the six sensor signals used by the saved XGBoost pipeline.")

    render_preset_controls("main")

    inputs: dict = {}
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            render_input_group("Thermal")
            inputs["Air temperature [K]"] = render_slider_input(
                "Air temperature [K]",
                st.session_state.get("input_Air temperature [K]", DEFAULT_INPUT["Air temperature [K]"]),
            )
            inputs["Process temperature [K]"] = render_slider_input(
                "Process temperature [K]",
                st.session_state.get("input_Process temperature [K]", DEFAULT_INPUT["Process temperature [K]"]),
            )

        with st.container(border=True):
            render_input_group("Wear")
            inputs["Tool wear [min]"] = render_slider_input(
                "Tool wear [min]",
                st.session_state.get("input_Tool wear [min]", DEFAULT_INPUT["Tool wear [min]"]),
            )

    with right:
        with st.container(border=True):
            render_input_group("Mechanical")
            inputs["Rotational speed [rpm]"] = render_slider_input(
                "Rotational speed [rpm]",
                st.session_state.get("input_Rotational speed [rpm]", DEFAULT_INPUT["Rotational speed [rpm]"]),
            )
            inputs["Torque [Nm]"] = render_slider_input(
                "Torque [Nm]",
                st.session_state.get("input_Torque [Nm]", DEFAULT_INPUT["Torque [Nm]"]),
            )

        with st.container(border=True):
            render_input_group("Appliance")
            default_type = st.session_state.get("input_Type", DEFAULT_INPUT["Type"])
            inputs["Type"] = st.selectbox(
                "Appliance Type",
                options=["L", "M", "H"],
                index=["L", "M", "H"].index(default_type),
                key="input_Type",
                format_func=lambda value: f"{value} — {TYPE_LABELS[value]} quality",
                help="Quality variant: Low (60%), Medium (30%), High (10%) in the training dataset.",
            )

    return inputs


def render_predict_tab(inputs: dict, pipeline, artifacts) -> None:
    result = run_prediction(pipeline, inputs)
    failure_prob = result["failure_probability"]
    risk_tier, _ = classify_risk(failure_prob)
    risk_color = RISK_COLORS[risk_tier]

    render_health_status_card(
        failure_prob,
        risk_tier,
        risk_color,
        result["predicted_label"],
    )

    X_transformed = ex.transform_features(
        artifacts.pipeline,
        result["input_df"],
        artifacts.feature_names,
    )
    shap_values, expected_value = ex.compute_shap_values(artifacts.classifier, X_transformed)
    local_shap = build_local_shap_dataframe(shap_values[0], artifacts.feature_names)
    stakeholder_shap = aggregate_shap_for_stakeholders(local_shap)

    st.markdown("### Why is the model predicting this?", help=None)
    st.caption("Local SHAP explanation for the current operating conditions only.")

    insight = build_shap_insight(stakeholder_shap)
    st.markdown(f'<div class="insight-text">{insight}</div>', unsafe_allow_html=True)

    render_shap_contribution_chart(stakeholder_shap)
    st.markdown("**Contribution ranking**")
    render_shap_ranking_table(stakeholder_shap)

    with st.expander("Detailed SHAP waterfall", expanded=False):
        st.caption("Secondary view with all eight transformed model features.")
        render_shap_waterfall(
            shap_values,
            expected_value,
            X_transformed,
            artifacts.feature_names,
        )

    action_items = build_action_items(failure_prob, inputs, local_shap)
    render_action_items(action_items)


def render_model_insights_tab() -> None:
    st.markdown("### Model Performance")
    st.caption("Verified Milestone 2 holdout evaluation — not recomputed by this dashboard.")

    render_performance_cards()

    st.markdown(
        """
        <div class="insight-text">
        <strong>Why PR-AUC matters here:</strong> The dataset has severe class imbalance
        (~3.4% failure rate). PR-AUC focuses on the positive (failure) class and is often
        more informative than ROC-AUC when failures are rare.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Model Information")
        st.markdown(
            f"""
            - **Classifier:** XGBoost
            - **Artifact:** `models/model_pipeline.joblib`
            - **Decision threshold:** {PREDICTION_THRESHOLD:.1f}
            - **Evaluation split:** 20% stratified holdout (seed 42)
            """
        )

        st.markdown("#### Test-Set Performance")
        secondary = pd.DataFrame(
            [
                {"Metric": "ROC-AUC", "Value": f"{XGBOOST_TEST_METRICS['ROC-AUC']:.4f}"},
                {"Metric": "Precision", "Value": f"{XGBOOST_TEST_METRICS['Precision']:.4f}"},
                {"Metric": "Recall", "Value": f"{XGBOOST_TEST_METRICS['Recall']:.4f}"},
                {"Metric": "F1 Score", "Value": f"{XGBOOST_TEST_METRICS['F1-Score']:.4f}"},
                {"Metric": "PR-AUC", "Value": f"{XGBOOST_TEST_METRICS['PR-AUC']:.4f}"},
            ]
        )
        st.dataframe(secondary, use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("#### Feature Information")
        st.markdown(
            f"""
            **Raw inputs ({len(FEATURE_COLUMNS)})**

            {', '.join(FEATURE_COLUMNS)}

            **Transformed model features (8)**

            Scaled numeric sensors + one-hot encoded Type variants

            **Excluded leakage / ID columns**

            {', '.join(EXCLUDED_COLUMNS)}
            """
        )

        st.markdown("#### Global SHAP Reference")
        st.info(GLOBAL_SHAP_REFERENCE)


def render_about_tab() -> None:
    st.markdown(f"### About {APP_NAME}")

    render_about_section(
        f"What is {APP_NAME}?",
        f"<p>{APP_TAGLINE} {APP_NAME} is an industrial-style monitoring dashboard that estimates "
        "machine failure risk from operating telemetry and explains each prediction with local SHAP values.</p>",
    )
    render_about_section(
        "How it works",
        "<ul>"
        "<li>Accept six operating-condition inputs</li>"
        "<li>Run inference through the saved XGBoost pipeline</li>"
        "<li>Return failure probability, risk tier, and status</li>"
        "<li>Explain the prediction with local SHAP contributions</li>"
        "<li>Generate transparent, rule-based maintenance actions</li>"
        "</ul>",
    )
    render_about_section(
        "Model",
        "<p><strong>XGBoost classifier</strong> serialized with preprocessing in "
        "<code>models/model_pipeline.joblib</code>. Metrics shown in Model Insights "
        "come from the existing Milestone 2 holdout evaluation.</p>",
    )
    render_about_section(
        "Input signals",
        "<ul>"
        "<li><strong>Thermal:</strong> Air &amp; process temperature (K)</li>"
        "<li><strong>Mechanical:</strong> Rotational speed (rpm) &amp; torque (Nm)</li>"
        "<li><strong>Wear:</strong> Tool wear (min)</li>"
        "<li><strong>Appliance:</strong> Quality type (L / M / H)</li>"
        "</ul>",
    )
    render_about_section(
        "Dataset",
        "<p><a href='https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset'>"
        "UCI AI4I 2020 Predictive Maintenance Dataset</a> — 10,000 industrial telemetry records.</p>",
    )
    render_about_section(
        "Leakage prevention",
        f"<p>Failure-mode flags and identifiers are excluded from modeling: "
        f"{', '.join(EXCLUDED_COLUMNS)}.</p>",
    )
    render_about_section(
        "Technology stack",
        "<p>" + " · ".join(TECH_STACK) + "</p>",
    )


def main() -> None:
    inject_custom_css()

    if not os.path.exists(MODEL_PATH):
        render_page_header()
        st.error(f"Model artifact not found at `{MODEL_PATH}`. Train and save the pipeline first.")
        st.stop()

    try:
        pipeline = load_pipeline()
        artifacts = load_shap_artifacts()
        model_loaded = True
    except Exception as exc:
        pipeline = None
        artifacts = None
        model_loaded = False
        render_page_header()
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    render_sidebar(model_loaded=model_loaded)
    render_preset_controls("sidebar")

    render_page_header()

    tab_predict, tab_insights, tab_about = st.tabs(["Predict", "Model Insights", "About"])

    with tab_predict:
        inputs = render_operating_conditions()
        render_predict_tab(inputs, pipeline, artifacts)

    with tab_insights:
        render_model_insights_tab()

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
