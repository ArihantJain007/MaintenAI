"""
Training Module for ApplianceGuard AI
Handles stratified train/test splitting, dynamic class weighting,
model pipeline construction (Logistic Regression, Random Forest, XGBoost),
and model artifact serialization.
"""

import os
from typing import Tuple, Dict, Any
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

try:
    from src.preprocessing import build_preprocessor
except ImportError:
    from preprocessing import build_preprocessor


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Performs a stratified train/test split on features X and target y.

    Parameters:
    -----------
    X : pd.DataFrame
        Input feature matrix.
    y : pd.Series
        Target vector.
    test_size : float, default=0.2
        Fraction of data reserved for testing (20%).
    random_state : int, default=42
        Seed for reproducibility.

    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    print(f"[SPLIT] Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"[SPLIT] Train class balance -> 0: {(y_train == 0).sum()}, 1: {(y_train == 1).sum()} ({(y_train.mean()*100):.2f}%)")
    print(f"[SPLIT] Test class balance  -> 0: {(y_test == 0).sum()}, 1: {(y_test == 1).sum()} ({(y_test.mean()*100):.2f}%)")
    return X_train, X_test, y_train, y_test


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """
    Calculates the scale_pos_weight ratio (N_negative / N_positive) for XGBoost
    dynamically from the training target.

    Parameters:
    -----------
    y_train : pd.Series
        Training target labels.

    Returns:
    --------
    float
        Computed scale_pos_weight ratio.
    """
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    if num_pos == 0:
        raise ValueError("Positive class count in y_train is 0.")
    scale_pos_weight = num_neg / num_pos
    print(f"[WEIGHT] Dynamic scale_pos_weight computed: {scale_pos_weight:.4f}")
    return scale_pos_weight


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> Pipeline:
    """
    Trains a Logistic Regression baseline pipeline with balanced class weights.
    """
    preprocessor = build_preprocessor()
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=random_state))
    ])
    pipeline.fit(X_train, y_train)
    print("[TRAIN] Logistic Regression pipeline trained successfully.")
    return pipeline


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> Pipeline:
    """
    Trains a Random Forest classifier pipeline with balanced class weights.
    """
    preprocessor = build_preprocessor()
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=random_state))
    ])
    pipeline.fit(X_train, y_train)
    print("[TRAIN] Random Forest pipeline trained successfully.")
    return pipeline


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> Pipeline:
    """
    Trains an XGBoost classifier pipeline using dynamic scale_pos_weight.
    """
    scale_pos_weight = compute_scale_pos_weight(y_train)
    preprocessor = build_preprocessor()
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=100,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            eval_metric='logloss'
        ))
    ])
    pipeline.fit(X_train, y_train)
    print("[TRAIN] XGBoost pipeline trained successfully.")
    return pipeline


def save_model_pipeline(model_pipeline: Pipeline, file_path: str) -> str:
    """
    Serializes and saves a trained end-to-end model pipeline to disk.

    Parameters:
    -----------
    model_pipeline : Pipeline
        Trained scikit-learn Pipeline.
    file_path : str
        Target file path for joblib artifact.

    Returns:
    --------
    str
        Path to saved file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    joblib.dump(model_pipeline, file_path)
    print(f"[SAVED] Serialized model pipeline saved to '{file_path}'. Size: {os.path.getsize(file_path)/1024:.2f} KB")
    return file_path


def load_model_pipeline(file_path: str) -> Pipeline:
    """
    Loads a serialized model pipeline artifact from disk.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Model file not found at: '{file_path}'")
    pipeline = joblib.load(file_path)
    print(f"[LOADED] Loaded model pipeline from '{file_path}'.")
    return pipeline
