"""
Evaluation Module for ApplianceGuard AI
Calculates evaluation metrics (Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Confusion Matrix)
and produces model comparison tables.
"""

from typing import Dict, List, Any
import pandas as pd
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    accuracy_score
)
from sklearn.pipeline import Pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluates a trained model pipeline on test data across classification metrics.

    Parameters:
    -----------
    pipeline : Pipeline
        Trained scikit-learn Pipeline.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        True test target labels.
    model_name : str
        Name of the model for identification.
    threshold : float, default=0.5
        Classification decision threshold.

    Returns:
    --------
    Dict[str, Any]
        Dictionary containing calculated metrics and confusion matrix breakdown.
    """
    if not hasattr(pipeline, "predict_proba"):
        raise AttributeError("Pipeline does not support predict_proba.")

    # Calculate predicted probabilities for positive class (Failure = 1)
    y_probs = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_probs >= threshold).astype(int)

    # Compute confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Compute classification metrics
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)

    metrics = {
        "Model": model_name,
        "Accuracy": round(float(accuracy), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "F1-Score": round(float(f1), 4),
        "ROC-AUC": round(float(roc_auc), 4),
        "PR-AUC": round(float(pr_auc), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Confusion_Matrix": cm.tolist()
    }

    print(f"\n==================== {model_name.upper()} EVALUATION ====================")
    print(f"Accuracy         : {metrics['Accuracy']:.4f}")
    print(f"Precision        : {metrics['Precision']:.4f}")
    print(f"Recall           : {metrics['Recall']:.4f}")
    print(f"F1-Score         : {metrics['F1-Score']:.4f}")
    print(f"ROC-AUC          : {metrics['ROC-AUC']:.4f}")
    print(f"PR-AUC (Avg Prec): {metrics['PR-AUC']:.4f}")
    print(f"Confusion Matrix : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("=================================================================")

    return metrics


def compare_models(eval_results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Combines evaluation metric dictionaries into a comparative Pandas DataFrame.

    Parameters:
    -----------
    eval_results : List[Dict[str, Any]]
        List of metric dictionaries returned by evaluate_model.

    Returns:
    --------
    pd.DataFrame
        Formatted metric comparison table.
    """
    df_comp = pd.DataFrame(eval_results)
    display_cols = ["Model", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "Accuracy", "TP", "FP", "FN", "TN"]
    display_cols = [c for c in display_cols if c in df_comp.columns]
    return df_comp[display_cols]
