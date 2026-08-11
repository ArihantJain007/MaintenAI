"""
Dashboard helper verification tests.

These tests validate prediction, risk classification, recommendations, and local
SHAP integration against the existing saved model artifact. They do not retrain
or overwrite models/model_pipeline.joblib.
"""

import contextlib
import io
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.constants import DEFAULT_INPUT, HEALTHY_PRESET, MODEL_PATH
from app.prediction import (
    build_input_dataframe,
    build_local_shap_dataframe,
    classify_risk,
    run_prediction,
)
from app.recommendations import generate_recommendations
import src.explainability as ex
import src.train as tr


def _load_pipeline_quiet():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return tr.load_model_pipeline(MODEL_PATH)


def _load_shap_quiet():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return ex.load_shap_artifacts(MODEL_PATH)


def test_build_input_dataframe_shape_and_order():
    df = build_input_dataframe(DEFAULT_INPUT)
    assert df.shape == (1, 6)
    assert list(df.columns) == [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]


def test_run_prediction_outputs():
    pipeline = _load_pipeline_quiet()
    result = run_prediction(pipeline, DEFAULT_INPUT)

    assert 0.0 <= result["failure_probability"] <= 1.0
    assert result["predicted_class"] in [0, 1]
    assert result["predicted_label"] in ["Healthy", "Maintenance Required"]
    assert result["input_df"].shape == (1, 6)


def test_risk_tier_boundaries():
    assert classify_risk(0.10)[0] == "Low"
    assert classify_risk(0.30)[0] == "Monitor"
    assert classify_risk(0.59)[0] == "Monitor"
    assert classify_risk(0.60)[0] == "Critical"


def test_recommendations_for_high_risk_and_healthy():
    pipeline = _load_pipeline_quiet()
    artifacts = _load_shap_quiet()

    high_result = run_prediction(pipeline, DEFAULT_INPUT)
    high_x = ex.transform_features(
        artifacts.pipeline,
        high_result["input_df"],
        artifacts.feature_names,
    )
    high_shap, _ = ex.compute_shap_values(artifacts.classifier, high_x)
    high_local = build_local_shap_dataframe(high_shap[0], artifacts.feature_names)
    high_recs = generate_recommendations(
        high_result["failure_probability"],
        DEFAULT_INPUT,
        high_local,
    )
    assert len(high_recs) >= 2
    assert any("Top local risk drivers" in item for item in high_recs)

    healthy_result = run_prediction(pipeline, HEALTHY_PRESET)
    healthy_x = ex.transform_features(
        artifacts.pipeline,
        healthy_result["input_df"],
        artifacts.feature_names,
    )
    healthy_shap, _ = ex.compute_shap_values(artifacts.classifier, healthy_x)
    healthy_local = build_local_shap_dataframe(healthy_shap[0], artifacts.feature_names)
    healthy_recs = generate_recommendations(
        healthy_result["failure_probability"],
        HEALTHY_PRESET,
        healthy_local,
    )
    assert any("normal operating health" in item.lower() for item in healthy_recs)


def test_local_shap_shape_for_single_input():
    pipeline = _load_pipeline_quiet()
    artifacts = _load_shap_quiet()
    result = run_prediction(pipeline, DEFAULT_INPUT)

    X_transformed = ex.transform_features(
        artifacts.pipeline,
        result["input_df"],
        artifacts.feature_names,
    )
    shap_values, expected_value = ex.compute_shap_values(artifacts.classifier, X_transformed)
    local_shap = build_local_shap_dataframe(shap_values[0], artifacts.feature_names)

    assert shap_values.shape == (1, 8)
    assert local_shap.shape == (8, 2)
    assert expected_value is not None
    assert np.isfinite(shap_values).all()


def run_all_tests():
    print("=========================================================")
    print("RUNNING DASHBOARD TEST SUITE")
    print("=========================================================")
    test_build_input_dataframe_shape_and_order()
    print("[PASS] input dataframe shape and order")
    test_run_prediction_outputs()
    print("[PASS] prediction outputs")
    test_risk_tier_boundaries()
    print("[PASS] risk tier boundaries")
    test_recommendations_for_high_risk_and_healthy()
    print("[PASS] recommendations")
    test_local_shap_shape_for_single_input()
    print("[PASS] local SHAP integration")
    print("=========================================================")
    print("ALL DASHBOARD TESTS PASSED SUCCESSFULLY!")
    print("=========================================================")


if __name__ == "__main__":
    run_all_tests()
