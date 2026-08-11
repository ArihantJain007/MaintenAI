"""
SHAP-specific verification tests for Prompt 4.

These tests load the existing saved model pipeline only. They do not train,
retrain, or overwrite models/model_pipeline.joblib.
"""

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import src.data_processing as dp
import src.explainability as ex
import src.preprocessing as pp
import src.train as tr


MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model_pipeline.joblib")
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "ai4i2020.csv")


def test_saved_pipeline_transformed_feature_contract():
    artifacts = ex.load_shap_artifacts(MODEL_PATH)

    assert artifacts.feature_names == ex.EXPECTED_TRANSFORMED_FEATURES
    assert artifacts.classifier.__class__.__name__ == "XGBClassifier"
    assert getattr(artifacts.classifier, "n_features_in_", None) == 8


def test_transform_features_matches_classifier_input_shape():
    df = dp.load_dataset(DATA_PATH)
    X, _ = pp.prepare_features_and_target(df)
    artifacts = ex.load_shap_artifacts(MODEL_PATH)

    X_transformed = ex.transform_features(artifacts.pipeline, X.head(25), artifacts.feature_names)

    assert isinstance(X_transformed, pd.DataFrame)
    assert X_transformed.shape == (25, 8)
    assert list(X_transformed.columns) == ex.EXPECTED_TRANSFORMED_FEATURES


def test_shap_values_shape_and_global_importance():
    df = dp.load_dataset(DATA_PATH)
    X, _ = pp.prepare_features_and_target(df)
    artifacts = ex.load_shap_artifacts(MODEL_PATH)
    X_transformed = ex.transform_features(artifacts.pipeline, X.head(40), artifacts.feature_names)

    shap_values, expected_value = ex.compute_shap_values(artifacts.classifier, X_transformed)
    importance = ex.summarize_global_importance(shap_values, artifacts.feature_names)

    assert shap_values.shape == X_transformed.shape
    assert np.isfinite(shap_values).all()
    assert expected_value is not None
    assert importance.shape == (8, 3)
    assert list(importance.columns) == ["feature", "mean_abs_shap", "mean_shap"]
    assert set(importance["feature"]) == set(ex.EXPECTED_TRANSFORMED_FEATURES)
    assert importance["mean_abs_shap"].is_monotonic_decreasing


def test_saved_pipeline_prediction_still_works():
    pipeline = tr.load_model_pipeline(MODEL_PATH)
    sample_input = pd.DataFrame([{
        "Type": "L",
        "Air temperature [K]": 301.2,
        "Process temperature [K]": 311.5,
        "Rotational speed [rpm]": 1320,
        "Torque [Nm]": 68.4,
        "Tool wear [min]": 215,
    }])

    pred_class = pipeline.predict(sample_input)[0]
    pred_prob = pipeline.predict_proba(sample_input)[0, 1]

    assert pred_class in [0, 1]
    assert 0.0 <= pred_prob <= 1.0


def run_all_tests():
    print("=========================================================")
    print("RUNNING PROMPT 4 SHAP EXPLAINABILITY TEST SUITE")
    print("=========================================================")
    test_saved_pipeline_transformed_feature_contract()
    print("[PASS] saved pipeline transformed feature contract")
    test_transform_features_matches_classifier_input_shape()
    print("[PASS] transformed feature shape and labels")
    test_shap_values_shape_and_global_importance()
    print("[PASS] SHAP values and global importance")
    test_saved_pipeline_prediction_still_works()
    print("[PASS] saved pipeline inference")
    print("=========================================================")
    print("ALL PROMPT 4 SHAP TESTS PASSED SUCCESSFULLY!")
    print("=========================================================")


if __name__ == "__main__":
    run_all_tests()
