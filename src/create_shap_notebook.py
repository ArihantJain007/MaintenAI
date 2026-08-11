"""
Script to generate notebooks/03_shap_explainability.ipynb programmatically.

The notebook loads the existing saved model artifact and computes SHAP
explanations for the fitted XGBoost classifier. It does not train or save a
model pipeline.
"""

import json
import os


def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").split("\n")],
    }


def markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").split("\n")],
    }


def generate_shap_notebook():
    notebook_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "notebooks",
        "03_shap_explainability.ipynb",
    )
    os.makedirs(os.path.dirname(notebook_path), exist_ok=True)

    cells = [
        markdown_cell(
            """
# Prompt 4: SHAP Model Explainability
**Project**: MaintenAI — AI-Powered Predictive Maintenance & Machine Health Intelligence

This notebook explains the saved XGBoost model pipeline at `models/model_pipeline.joblib`.
It does not retrain, redesign, or overwrite the existing ML pipeline.
"""
        ),
        code_cell(
            """
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

sys.path.append(os.path.abspath('../src'))
import data_processing as dp
import preprocessing as pp
import train as tr
import explainability as ex

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline

print('SHAP explainability dependencies imported successfully.')
"""
        ),
        markdown_cell(
            """
## 1. Load Dataset And Recreate Analysis Split

The split is recreated only to select representative holdout rows for explanation. No model training occurs in this notebook.
"""
        ),
        code_cell(
            """
DATA_PATH = '../data/ai4i2020.csv'
MODEL_PATH = '../models/model_pipeline.joblib'

df_raw = dp.load_dataset(DATA_PATH)
X, y = pp.prepare_features_and_target(df_raw)
X_train, X_test, y_train, y_test = tr.split_data(X, y, test_size=0.2, random_state=42)

print(f'Raw dataset shape      : {df_raw.shape}')
print(f'Model input shape      : {X.shape}')
print(f'Holdout explain rows   : {X_test.shape[0]}')
print(f'Included raw features  : {list(X.columns)}')
"""
        ),
        markdown_cell(
            """
## 2. Load Existing Saved Pipeline

The saved artifact contains the fitted preprocessing step and fitted XGBoost classifier.
"""
        ),
        code_cell(
            """
artifacts = ex.load_shap_artifacts(MODEL_PATH)

print(f'Pipeline steps         : {[name for name, _ in artifacts.pipeline.steps]}')
print(f'Classifier             : {artifacts.classifier.__class__.__name__}')
print(f'Classifier features    : {getattr(artifacts.classifier, \"n_features_in_\", None)}')
print('Transformed SHAP features:')
for idx, feature in enumerate(artifacts.feature_names, 1):
    print(f'  {idx}. {feature}')
"""
        ),
        markdown_cell(
            """
## 3. Transform Holdout Features

SHAP is computed on the exact 8 transformed columns consumed by XGBoost.
"""
        ),
        code_cell(
            """
X_test_transformed = ex.transform_features(artifacts.pipeline, X_test, artifacts.feature_names)

print(f'Transformed holdout shape: {X_test_transformed.shape}')
X_test_transformed.head()
"""
        ),
        markdown_cell(
            """
## 4. Compute SHAP Values

The analysis uses a deterministic sample of holdout records to keep execution fast while preserving the fitted model behavior.
"""
        ),
        code_cell(
            """
EXPLAIN_SAMPLE_SIZE = 500
X_explain = X_test_transformed.sample(
    n=min(EXPLAIN_SAMPLE_SIZE, len(X_test_transformed)),
    random_state=42
)

shap_values, expected_value = ex.compute_shap_values(artifacts.classifier, X_explain)

print(f'Explained sample shape : {X_explain.shape}')
print(f'SHAP value shape       : {shap_values.shape}')
print(f'Expected value         : {expected_value}')
"""
        ),
        markdown_cell(
            """
## 5. Global SHAP Importance

Mean absolute SHAP value ranks the transformed features by average contribution magnitude.
"""
        ),
        code_cell(
            """
global_importance = ex.summarize_global_importance(shap_values, artifacts.feature_names)
global_importance
"""
        ),
        code_cell(
            """
plt.figure(figsize=(9, 5))
plt.barh(global_importance['feature'][::-1], global_importance['mean_abs_shap'][::-1], color='#2f6f9f')
plt.xlabel('Mean absolute SHAP value')
plt.ylabel('Transformed feature')
plt.title('Global SHAP Feature Importance - XGBoost')
plt.tight_layout()
plt.show()
"""
        ),
        markdown_cell(
            """
## 6. SHAP Summary Plot

The summary plot shows both contribution magnitude and transformed feature values across the holdout explanation sample.
"""
        ),
        code_cell(
            """
shap.summary_plot(shap_values, X_explain, feature_names=artifacts.feature_names, show=False)
plt.title('SHAP Summary Plot - Transformed Model Features')
plt.tight_layout()
plt.show()
"""
        ),
        markdown_cell(
            """
## 7. Local Failure Explanation

The waterfall plot below explains a high-risk holdout record using the same transformed feature space.
"""
        ),
        code_cell(
            """
holdout_probs = artifacts.pipeline.predict_proba(X_test)[:, 1]
local_position = int(np.argmax(holdout_probs))
local_raw_index = X_test.index[local_position]

X_local_raw = X_test.loc[[local_raw_index]]
X_local_transformed = ex.transform_features(artifacts.pipeline, X_local_raw, artifacts.feature_names)
local_shap_values, local_expected_value = ex.compute_shap_values(artifacts.classifier, X_local_transformed)

print(f'Raw row index          : {local_raw_index}')
print(f'Predicted class        : {artifacts.pipeline.predict(X_local_raw)[0]}')
print(f'Failure probability    : {holdout_probs[local_position]:.4f}')
print('Raw telemetry input:')
display(X_local_raw)
print('Transformed model input:')
display(X_local_transformed)
"""
        ),
        code_cell(
            """
local_base_value = local_expected_value
if isinstance(local_base_value, (list, tuple, np.ndarray)):
    local_base_value = np.asarray(local_base_value).reshape(-1)[-1]

local_explanation = shap.Explanation(
    values=local_shap_values[0],
    base_values=local_base_value,
    data=X_local_transformed.iloc[0].values,
    feature_names=artifacts.feature_names,
)

shap.plots.waterfall(local_explanation, show=False)
plt.tight_layout()
plt.show()
"""
        ),
        markdown_cell(
            """
## 8. Milestone Notes

- Explanations are tied to the saved XGBoost pipeline artifact.
- SHAP is computed on the actual 8 transformed model features.
- Leakage columns remain excluded.
- The trained model artifact is loaded only and is not overwritten.
"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python (.venv)",
                "language": "python",
                "name": "applianceguard_venv",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"[SUCCESS] Generated notebook at '{notebook_path}'.")


if __name__ == "__main__":
    generate_shap_notebook()
