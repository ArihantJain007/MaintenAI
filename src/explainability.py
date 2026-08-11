"""
SHAP explainability utilities for the saved ApplianceGuard AI model pipeline.

This module treats models/model_pipeline.joblib as an existing, fitted artifact.
It does not train, tune, or save the model pipeline.
"""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

try:
    from src.preprocessing import FEATURE_COLUMNS
    from src.train import load_model_pipeline
except ImportError:
    from preprocessing import FEATURE_COLUMNS
    from train import load_model_pipeline


EXPECTED_TRANSFORMED_FEATURES: List[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_H",
    "Type_L",
    "Type_M",
]


@dataclass(frozen=True)
class ShapArtifacts:
    """Container for the fitted pipeline pieces needed for SHAP analysis."""

    pipeline: Pipeline
    preprocessor: object
    classifier: object
    feature_names: List[str]


def load_shap_artifacts(model_path: str) -> ShapArtifacts:
    """
    Loads the fitted model pipeline and extracts its SHAP-ready components.

    Parameters:
    -----------
    model_path : str
        Path to the saved joblib pipeline artifact.

    Returns:
    --------
    ShapArtifacts
        Fitted pipeline, preprocessor, classifier, and transformed feature names.
    """
    pipeline = load_model_pipeline(model_path)

    if not hasattr(pipeline, "named_steps"):
        raise TypeError("Loaded artifact must be a scikit-learn Pipeline with named steps.")
    if "preprocessor" not in pipeline.named_steps:
        raise KeyError("Pipeline is missing required 'preprocessor' step.")
    if "classifier" not in pipeline.named_steps:
        raise KeyError("Pipeline is missing required 'classifier' step.")

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = get_transformed_feature_names(preprocessor)

    if feature_names != EXPECTED_TRANSFORMED_FEATURES:
        raise ValueError(
            "Unexpected transformed feature layout. "
            f"Expected {EXPECTED_TRANSFORMED_FEATURES}, got {feature_names}."
        )

    return ShapArtifacts(
        pipeline=pipeline,
        preprocessor=preprocessor,
        classifier=classifier,
        feature_names=feature_names,
    )


def get_transformed_feature_names(preprocessor: object) -> List[str]:
    """
    Returns clean transformed feature names from the fitted ColumnTransformer.

    The fitted preprocessor reports names such as 'num__Torque [Nm]' and
    'cat__Type_L'. This function removes transformer prefixes while preserving
    the exact 8-column order consumed by the XGBoost classifier.
    """
    if not hasattr(preprocessor, "get_feature_names_out"):
        raise AttributeError("Preprocessor does not expose get_feature_names_out().")

    raw_names = list(preprocessor.get_feature_names_out())
    return [name.split("__", 1)[1] if "__" in name else name for name in raw_names]


def validate_raw_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Validates and orders raw model input columns before preprocessing.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError("Input features must be provided as a Pandas DataFrame.")

    missing_features = [feature for feature in FEATURE_COLUMNS if feature not in X.columns]
    if missing_features:
        raise KeyError(f"Missing required model feature columns: {missing_features}")

    return X[FEATURE_COLUMNS].copy()


def transform_features(
    pipeline: Pipeline,
    X: pd.DataFrame,
    feature_names: Optional[Iterable[str]] = None
) -> pd.DataFrame:
    """
    Applies the fitted preprocessing step and returns an 8-column DataFrame.
    """
    X_ordered = validate_raw_features(X)

    if "preprocessor" not in pipeline.named_steps:
        raise KeyError("Pipeline is missing required 'preprocessor' step.")

    preprocessor = pipeline.named_steps["preprocessor"]
    names = list(feature_names) if feature_names is not None else get_transformed_feature_names(preprocessor)
    transformed = preprocessor.transform(X_ordered)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return pd.DataFrame(transformed, columns=names, index=X_ordered.index)


def build_tree_explainer(classifier: object) -> shap.TreeExplainer:
    """
    Builds a SHAP TreeExplainer for the fitted XGBoost classifier.

    SHAP values are computed in the model's raw margin space, which is the
    stable default for tree models and avoids changing the saved pipeline.
    """
    return shap.TreeExplainer(classifier)


def compute_shap_values(
    classifier: object,
    X_transformed: pd.DataFrame
) -> Tuple[np.ndarray, object]:
    """
    Computes SHAP values for transformed model features.

    Returns:
    --------
    Tuple[np.ndarray, object]
        SHAP value matrix with shape (n_samples, n_features) and the explainer's
        expected value.
    """
    if not isinstance(X_transformed, pd.DataFrame):
        raise ValueError("X_transformed must be a Pandas DataFrame.")

    explainer = build_tree_explainer(classifier)

    # XGBoost's DMatrix rejects feature names containing characters such as
    # brackets. The DataFrame still carries readable labels for downstream
    # plots/tables, but SHAP receives only the numeric matrix.
    shap_values = explainer.shap_values(X_transformed.to_numpy())

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]

    if shap_values.shape != X_transformed.shape:
        raise ValueError(
            "SHAP output shape does not match transformed feature matrix. "
            f"Expected {X_transformed.shape}, got {shap_values.shape}."
        )

    return shap_values, explainer.expected_value


def summarize_global_importance(
    shap_values: np.ndarray,
    feature_names: Iterable[str]
) -> pd.DataFrame:
    """
    Creates a global SHAP importance table using mean absolute contribution.
    """
    values = np.asarray(shap_values)
    names = list(feature_names)

    if values.ndim != 2:
        raise ValueError("shap_values must be a 2D array.")
    if values.shape[1] != len(names):
        raise ValueError("Number of feature names must match SHAP value columns.")

    importance = pd.DataFrame({
        "feature": names,
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_shap": values.mean(axis=0),
    })

    return importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
