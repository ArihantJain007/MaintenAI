"""Reusable UI helpers and styling for the MaintenAI dashboard."""

from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from app.constants import (
    APP_NAME,
    APP_SUBTITLE,
    APP_TAGLINE,
    FEATURE_DISPLAY,
    FEATURE_RANGES,
    PREDICTION_THRESHOLD,
    RISK_COLORS,
    RISK_ICONS,
    TYPE_LABELS,
    UI_COLORS,
    XGBOOST_TEST_METRICS,
)

STAKEHOLDER_FEATURE_ORDER = [
    "Type",
    "Air Temperature",
    "Process Temperature",
    "Rotational Speed",
    "Torque",
    "Tool Wear",
]

RAW_TO_STAKEHOLDER = {
    "Air temperature [K]": "Air Temperature",
    "Process temperature [K]": "Process Temperature",
    "Rotational speed [rpm]": "Rotational Speed",
    "Torque [Nm]": "Torque",
    "Tool wear [min]": "Tool Wear",
}


def inject_custom_css() -> None:
    """Applies global dashboard styling."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1rem;
                padding-bottom: 1.25rem;
                max-width: 1180px;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
            }
            [data-testid="stSidebar"] * {
                color: #e2e8f0 !important;
            }
            [data-testid="stSidebar"] .stButton > button {
                background: #334155;
                border: 1px solid #475569;
                color: #f8fafc !important;
                border-radius: 8px;
                font-weight: 600;
            }
            [data-testid="stSidebar"] .stButton > button:hover {
                background: #475569;
                border-color: #64748b;
            }
            .app-header {
                background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
                border-radius: 12px;
                padding: 1.35rem 1.75rem;
                margin-bottom: 1rem;
                border: 1px solid #1e293b;
                box-shadow: 0 4px 24px rgba(15, 23, 42, 0.12);
            }
            .app-header h1 {
                color: #f8fafc;
                font-size: 1.75rem;
                font-weight: 700;
                margin: 0 0 0.3rem 0;
                letter-spacing: -0.02em;
            }
            .app-header .subtitle {
                color: #94a3b8;
                font-size: 0.95rem;
                font-weight: 500;
                margin: 0 0 0.55rem 0;
            }
            .app-header .description {
                color: #cbd5e1;
                font-size: 0.88rem;
                line-height: 1.5;
                margin: 0;
                max-width: 720px;
            }
            .input-group-title {
                color: #334155;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.07em;
                text-transform: uppercase;
                margin: 0 0 0.35rem 0;
            }
            .health-card {
                background: #ffffff;
                border-radius: 12px;
                padding: 1.15rem 1.35rem 1rem 1.35rem;
                border: 1px solid #e2e8f0;
                box-shadow: 0 2px 12px rgba(15, 23, 42, 0.07);
                margin: 0.5rem 0 0.85rem 0;
                color: #0f172a !important;
            }
            .health-card * {
                color: inherit;
            }
            .health-card-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 0.85rem;
            }
            .health-card-title {
                color: #0f172a !important;
                font-size: 1rem;
                font-weight: 700;
                margin: 0;
            }
            .risk-badge {
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                padding: 0.3rem 0.75rem;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
            }
            .health-metrics {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 0.75rem;
                margin-bottom: 0.85rem;
            }
            .metric-block {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 0.65rem 0.75rem;
            }
            .metric-label {
                color: #64748b !important;
                font-size: 0.68rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 0.2rem;
            }
            .metric-value {
                color: #0f172a !important;
                font-size: 1.65rem;
                font-weight: 700;
                line-height: 1.1;
            }
            .metric-value-sm {
                color: #0f172a !important;
                font-size: 1.1rem;
                font-weight: 700;
                letter-spacing: 0.03em;
            }
            .status-pill {
                display: inline-block;
                padding: 0.25rem 0.6rem;
                border-radius: 6px;
                font-size: 0.82rem;
                font-weight: 600;
            }
            .risk-meter-wrap {
                margin: 0;
            }
            .risk-meter-track {
                position: relative;
                height: 10px;
                background: #f1f5f9;
                border-radius: 999px;
                border: 1px solid #e2e8f0;
            }
            .risk-meter-fill {
                height: 100%;
                border-radius: 999px;
            }
            .risk-meter-threshold {
                position: absolute;
                top: -3px;
                width: 2px;
                height: 16px;
                background: #475569;
                transform: translateX(-50%);
            }
            .risk-meter-labels {
                display: flex;
                justify-content: space-between;
                color: #64748b !important;
                font-size: 0.68rem;
                margin-top: 0.3rem;
            }
            .risk-meter-caption {
                color: #475569 !important;
                font-size: 0.82rem;
                line-height: 1.45;
                margin: 0.55rem 0 0 0;
            }
            .shap-legend {
                display: flex;
                gap: 1rem;
                margin-bottom: 0.5rem;
                font-size: 0.78rem;
                color: #475569;
            }
            .shap-legend-item {
                display: flex;
                align-items: center;
                gap: 0.35rem;
            }
            .legend-dot {
                width: 9px;
                height: 9px;
                border-radius: 2px;
            }
            .insight-text {
                background: #f8fafc;
                border-left: 3px solid #3b82f6;
                padding: 0.65rem 0.85rem;
                border-radius: 0 8px 8px 0;
                color: #334155 !important;
                font-size: 0.86rem;
                line-height: 1.5;
                margin: 0.35rem 0 0.65rem 0;
            }
            .section-heading {
                margin-top: 0.25rem !important;
                margin-bottom: 0.15rem !important;
            }
            .actions-panel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 0.85rem 1rem;
                margin-top: 0.65rem;
            }
            .actions-panel h4 {
                color: #0f172a !important;
                font-size: 0.95rem;
                margin: 0 0 0.55rem 0;
            }
            .action-item {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 0.7rem 0.85rem;
                margin-bottom: 0.5rem;
            }
            .action-title {
                color: #0f172a !important;
                font-weight: 700;
                font-size: 0.9rem;
                margin-bottom: 0.2rem;
            }
            .action-detail {
                color: #64748b !important;
                font-size: 0.82rem;
                line-height: 1.45;
                margin: 0;
            }
            .perf-metric-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 0.9rem 1rem;
                text-align: center;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            }
            .perf-metric-card .label {
                color: #64748b !important;
                font-size: 0.68rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.06em;
            }
            .perf-metric-card .value {
                color: #0f172a !important;
                font-size: 1.5rem;
                font-weight: 700;
                margin-top: 0.25rem;
            }
            .about-section {
                margin-bottom: 0.85rem;
            }
            .about-section h4 {
                color: #0f172a !important;
                font-size: 0.92rem;
                font-weight: 700;
                margin: 0 0 0.35rem 0;
            }
            .about-section p, .about-section li {
                color: #475569 !important;
                font-size: 0.86rem;
                line-height: 1.5;
            }
            .sidebar-status {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 10px;
                padding: 0.75rem 0.9rem;
                margin-bottom: 0.85rem;
            }
            .preset-label {
                font-size: 0.68rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: #94a3b8 !important;
                margin-bottom: 0.35rem;
            }
            div[data-testid="stVerticalBlockBorderWrapper"] {
                padding: 0.65rem 0.85rem 0.45rem 0.85rem;
                margin-bottom: 0.55rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header() -> None:
    st.markdown(
        f"""
        <div class="app-header">
            <h1>{APP_NAME}</h1>
            <div class="subtitle">{APP_SUBTITLE}</div>
            <p class="description">
                {APP_TAGLINE}
                Monitor operating conditions and estimate machine failure risk from thermal,
                mechanical, and wear signals to support proactive maintenance decisions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(model_loaded: bool = True) -> None:
    st.sidebar.markdown("### System Status")
    status_text = "Model pipeline loaded" if model_loaded else "Model unavailable"
    status_color = "#22c55e" if model_loaded else "#ef4444"
    st.sidebar.markdown(
        f"""
        <div class="sidebar-status">
            <div style="font-size:0.68rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#94a3b8;">Status</div>
            <div style="margin-top:0.3rem;font-weight:600;color:#f8fafc;">
                <span style="color:{status_color};">●</span> {status_text}
            </div>
            <div style="margin-top:0.4rem;font-size:0.74rem;color:#94a3b8;">XGBoost · Threshold {PREDICTION_THRESHOLD:.1f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="preset-label">Quick Presets</div>', unsafe_allow_html=True)
    st.sidebar.caption("Load representative operating profiles into the Predict tab.")


def display_feature_name(feature: str) -> str:
    if feature in FEATURE_DISPLAY:
        return FEATURE_DISPLAY[feature][0]
    if feature.startswith("Type_"):
        variant = feature.split("_", 1)[1]
        return f"Type ({TYPE_LABELS.get(variant, variant)})"
    return feature


def aggregate_shap_for_stakeholders(local_shap: pd.DataFrame) -> pd.DataFrame:
    """Aggregates one-hot Type SHAP columns into a single stakeholder-facing Type row."""
    aggregated: Dict[str, float] = {name: 0.0 for name in STAKEHOLDER_FEATURE_ORDER}
    type_total = 0.0

    for _, row in local_shap.iterrows():
        feature = row["feature"]
        value = float(row["shap_value"])
        if feature.startswith("Type"):
            type_total += value
        elif feature in RAW_TO_STAKEHOLDER:
            aggregated[RAW_TO_STAKEHOLDER[feature]] += value

    aggregated["Type"] = type_total
    rows = [{"feature": name, "shap_value": aggregated[name]} for name in STAKEHOLDER_FEATURE_ORDER]
    result = pd.DataFrame(rows)
    return result.sort_values("shap_value", key=np.abs, ascending=False).reset_index(drop=True)


def render_health_status_card(
    failure_prob: float,
    risk_tier: str,
    risk_color: str,
    predicted_label: str,
) -> None:
    icon = RISK_ICONS.get(risk_tier, "●")
    status_bg = "#ecfdf5" if predicted_label == "Healthy" else "#fef2f2"
    status_color = "#166534" if predicted_label == "Healthy" else "#991b1b"
    pct = min(max(failure_prob * 100, 0.0), 100.0)
    threshold_pct = PREDICTION_THRESHOLD * 100

    st.markdown(
        f"""
        <div class="health-card">
            <div class="health-card-header">
                <p class="health-card-title">Equipment Health Assessment</p>
                <span class="risk-badge" style="background:{risk_color}22;color:{risk_color};border:1px solid {risk_color}66;">
                    {icon} {risk_tier.upper()} RISK
                </span>
            </div>
            <div class="health-metrics">
                <div class="metric-block">
                    <div class="metric-label">Failure Probability</div>
                    <div class="metric-value">{pct:.1f}%</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Risk Tier</div>
                    <div class="metric-value-sm">{risk_tier.upper()}</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Status</div>
                    <span class="status-pill" style="background:{status_bg};color:{status_color};">
                        {predicted_label}
                    </span>
                </div>
            </div>
            <div class="risk-meter-wrap">
                <div class="risk-meter-track">
                    <div class="risk-meter-fill" style="width:{pct:.1f}%; background:{risk_color}; opacity:0.9;"></div>
                    <div class="risk-meter-threshold" style="left:{threshold_pct:.1f}%;"></div>
                </div>
                <div class="risk-meter-labels">
                    <span>0%</span>
                    <span>Threshold {threshold_pct:.0f}%</span>
                    <span>100%</span>
                </div>
                <p class="risk-meter-caption">
                    For the current operating conditions, the model estimates a
                    <strong style="color:#0f172a !important;">{pct:.1f}%</strong> probability of machine failure.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_shap_insight(stakeholder_shap: pd.DataFrame) -> str:
    positive = stakeholder_shap[stakeholder_shap["shap_value"] > 0]
    negative = stakeholder_shap[stakeholder_shap["shap_value"] < 0]

    if not positive.empty:
        top = positive.iloc[0]
        return (
            f"<strong>{top['feature']}</strong> is the strongest factor "
            f"<strong>increasing</strong> the predicted failure risk "
            f"(SHAP {top['shap_value']:+.3f})."
        )
    if not negative.empty:
        top = negative.iloc[0]
        return (
            f"<strong>{top['feature']}</strong> is the strongest factor "
            f"<strong>reducing</strong> the predicted failure risk "
            f"(SHAP {top['shap_value']:+.3f})."
        )
    return "All feature contributions are near neutral for this prediction."


def render_shap_contribution_chart(stakeholder_shap: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="shap-legend">
            <div class="shap-legend-item">
                <div class="legend-dot" style="background:#dc2626;"></div>
                Increases failure risk
            </div>
            <div class="shap-legend-item">
                <div class="legend-dot" style="background:#16a34a;"></div>
                Reduces failure risk
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    plot_df = stakeholder_shap.sort_values("shap_value").copy()
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    colors = [UI_COLORS["risk_up"] if v > 0 else UI_COLORS["risk_down"] for v in plot_df["shap_value"]]
    ax.barh(plot_df["feature"], plot_df["shap_value"], color=colors, height=0.58)
    ax.axvline(0, color="#64748b", linewidth=0.9, linestyle="-")
    ax.set_xlabel("SHAP contribution", fontsize=9, color="#475569")
    ax.tick_params(colors="#475569", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#e2e8f0")
    ax.spines["bottom"].set_color("#e2e8f0")
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def render_shap_ranking_table(stakeholder_shap: pd.DataFrame) -> None:
    ranked = stakeholder_shap.copy()
    ranked["Effect"] = ranked["shap_value"].apply(
        lambda value: "↑ Risk" if value > 0 else "↓ Risk" if value < 0 else "Neutral"
    )
    ranked["SHAP"] = ranked["shap_value"].map(lambda value: f"{value:+.3f}")
    st.dataframe(
        ranked[["feature", "SHAP", "Effect"]].rename(columns={"feature": "Feature"}),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Feature": st.column_config.TextColumn("Feature", width="medium"),
            "SHAP": st.column_config.TextColumn("SHAP", width="small"),
            "Effect": st.column_config.TextColumn("Effect", width="small"),
        },
    )


def render_shap_waterfall(
    shap_values: np.ndarray,
    expected_value: Any,
    x_transformed: pd.DataFrame,
    feature_names: List[str],
) -> None:
    base_value = expected_value
    if isinstance(base_value, (list, tuple, np.ndarray)):
        base_value = np.asarray(base_value).reshape(-1)[-1]

    display_names = [display_feature_name(name) for name in feature_names]
    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=base_value,
        data=x_transformed.iloc[0].values,
        feature_names=display_names,
    )
    fig = plt.figure(figsize=(7.0, 2.4))
    shap.plots.waterfall(explanation, max_display=8, show=False)
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)


def render_action_items(action_items: List[Dict[str, str]]) -> None:
    items_html = "".join(
        f"""
        <div class="action-item">
            <div class="action-title">{idx}. {item["title"]}</div>
            <p class="action-detail">{item["detail"]}</p>
        </div>
        """
        for idx, item in enumerate(action_items, start=1)
    )
    st.markdown(
        f"""
        <div class="actions-panel">
            <h4>Recommended Actions</h4>
            {items_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_performance_cards() -> None:
    cards = [
        ("PR-AUC", XGBOOST_TEST_METRICS["PR-AUC"]),
        ("Recall", XGBOOST_TEST_METRICS["Recall"]),
        ("F1 Score", XGBOOST_TEST_METRICS["F1-Score"]),
        ("Precision", XGBOOST_TEST_METRICS["Precision"]),
    ]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="perf-metric-card">
                    <div class="label">{label}</div>
                    <div class="value">{value:.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_about_section(title: str, body_html: str) -> None:
    st.markdown(
        f"""
        <div class="about-section">
            <h4>{title}</h4>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_group(title: str) -> None:
    st.markdown(f'<p class="input-group-title">{title}</p>', unsafe_allow_html=True)


def render_slider_input(feature: str, default: float) -> Any:
    label, unit = FEATURE_DISPLAY.get(feature, (feature, ""))
    min_val, max_val = FEATURE_RANGES[feature]
    help_text = f"Valid range from dataset: {min_val} – {max_val} {unit}".strip()

    if feature in ("Rotational speed [rpm]", "Tool wear [min]"):
        return st.slider(
            f"{label} ({unit})",
            min_value=int(min_val),
            max_value=int(max_val),
            value=int(default),
            key=f"input_{feature}",
            help=help_text,
        )
    return st.slider(
        f"{label} ({unit})",
        min_value=float(min_val),
        max_value=float(max_val),
        value=float(default),
        step=0.1,
        key=f"input_{feature}",
        help=help_text,
    )
