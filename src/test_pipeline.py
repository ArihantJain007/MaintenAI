"""
Test Suite for Milestone 2 Machine Learning Pipeline
Verifies feature separation, column exclusion, stratified splitting,
preprocessing transformations, model training, evaluation, artifact serialization,
and sample inference through saved pipeline.
"""

import os
import sys
import numpy as np
import pandas as pd

# Add root project directory to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import src.data_processing as dp
import src.preprocessing as pp
import src.train as tr
import src.evaluate as ev


def test_data_loading_and_exclusion():
    dataset_path = os.path.join(PROJECT_ROOT, "data", "ai4i2020.csv")
    df = dp.load_dataset(dataset_path)
    X, y = pp.prepare_features_and_target(df)
    
    assert X.shape == (10000, 6), f"Expected X shape (10000, 6), got {X.shape}"
    assert y.shape == (10000,), f"Expected y shape (10000,), got {y.shape}"
    
    excluded_check = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"]
    for col in excluded_check:
        assert col not in X.columns, f"Leakage/identifier column '{col}' found in features X!"
        
    print("[PASS] test_data_loading_and_exclusion passed.")
    return X, y


def test_stratified_split(X, y):
    X_train, X_test, y_train, y_test = tr.split_data(X, y, test_size=0.2, random_state=42)
    
    assert len(X_train) == 8000, f"Expected 8000 train rows, got {len(X_train)}"
    assert len(X_test) == 2000, f"Expected 2000 test rows, got {len(X_test)}"
    
    train_rate = y_train.mean()
    test_rate = y_test.mean()
    assert abs(train_rate - test_rate) < 0.005, f"Stratification failed: train rate {train_rate:.4f} vs test rate {test_rate:.4f}"
    
    print("[PASS] test_stratified_split passed.")
    return X_train, X_test, y_train, y_test


def test_preprocessor_transformation(X_train):
    preprocessor = pp.build_preprocessor()
    X_train_trans = preprocessor.fit_transform(X_train)
    
    # 5 numerical features + 3 OHE categorical features = 8 columns
    assert X_train_trans.shape == (8000, 8), f"Expected transformed shape (8000, 8), got {X_train_trans.shape}"
    print("[PASS] test_preprocessor_transformation passed.")


def test_model_training_and_serialization(X_train, X_test, y_train, y_test):
    # Train Logistic Regression
    lr_pipeline = tr.train_logistic_regression(X_train, y_train)
    lr_metrics = ev.evaluate_model(lr_pipeline, X_test, y_test, "Logistic Regression")
    
    # Train Random Forest
    rf_pipeline = tr.train_random_forest(X_train, y_train)
    rf_metrics = ev.evaluate_model(rf_pipeline, X_test, y_test, "Random Forest")

    # Train XGBoost
    xgb_pipeline = tr.train_xgboost(X_train, y_train)
    xgb_metrics = ev.evaluate_model(xgb_pipeline, X_test, y_test, "XGBoost")

    # Verify metrics structure
    for m in [lr_metrics, rf_metrics, xgb_metrics]:
        assert "Precision" in m and "Recall" in m and "F1-Score" in m and "PR-AUC" in m
        assert 0.0 <= m["Recall"] <= 1.0

    # Save artifact (saving XGBoost pipeline)
    model_path = os.path.join(PROJECT_ROOT, "models", "model_pipeline.joblib")
    tr.save_model_pipeline(xgb_pipeline, model_path)
    assert os.path.exists(model_path), "Model artifact file was not created!"

    # Reload artifact
    loaded_pipeline = tr.load_model_pipeline(model_path)

    # Test inference on sample input
    sample_input = pd.DataFrame([{
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1400,
        "Torque [Nm]": 65.0,
        "Tool wear [min]": 210
    }])

    pred_class = loaded_pipeline.predict(sample_input)[0]
    pred_prob = loaded_pipeline.predict_proba(sample_input)[0, 1]

    assert pred_class in [0, 1], f"Invalid prediction class {pred_class}"
    assert 0.0 <= pred_prob <= 1.0, f"Invalid probability {pred_prob}"

    print(f"[PASS] Sample Inference Test -> Predicted Class: {pred_class}, Failure Probability: {pred_prob:.4f}")
    print("[PASS] test_model_training_and_serialization passed.")


def run_all_tests():
    print("=========================================================")
    print("RUNNING MILESTONE 2 PIPELINE INTEGRATION TEST SUITE")
    print("=========================================================")
    X, y = test_data_loading_and_exclusion()
    X_train, X_test, y_train, y_test = test_stratified_split(X, y)
    test_preprocessor_transformation(X_train)
    test_model_training_and_serialization(X_train, X_test, y_train, y_test)
    print("=========================================================")
    print("ALL MILESTONE 2 TESTS PASSED SUCCESSFULLY!")
    print("=========================================================")


if __name__ == "__main__":
    run_all_tests()
