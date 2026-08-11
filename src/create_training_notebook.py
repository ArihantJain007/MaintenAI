"""
Script to generate notebooks/02_model_training.ipynb programmatically.
"""

import os
import json


def generate_training_notebook():
    notebook_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "notebooks",
        "02_model_training.ipynb"
    )
    os.makedirs(os.path.dirname(notebook_path), exist_ok=True)

    cells = []

    # Cell 1: Title & Description
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Milestone 2: Data Preprocessing, Model Training & Evaluation\n",
            "**Project**: MaintenAI — AI-Powered Predictive Maintenance & Machine Health Intelligence  \n",
            "**Target**: `Machine failure` (0 = Healthy, 1 = Failure)  \n",
            "\n",
            "---\n",
            "### Notebook Workflow:\n",
            "1. **Load Dataset**: Ingest UCI AI4I 2020 Predictive Maintenance dataset.\n",
            "2. **Define X & y**: Isolate target `Machine failure`.\n",
            "3. **Exclude Identifiers & Leakage**: Exclude `UDI`, `Product ID`, and failure mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).\n",
            "4. **Categorize Features**: Identify numerical vs. categorical operational features.\n",
            "5. **Stratified Train/Test Split**: 80% Train, 20% Test reserving unseen test data.\n",
            "6. **Build Preprocessing Pipeline**: Fit `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) exclusively on training set.\n",
            "7. **Train Logistic Regression**: Baseline linear model with `class_weight='balanced'`.\n",
            "8. **Train Random Forest**: Ensemble tree classifier with `class_weight='balanced'`.\n",
            "9. **Train XGBoost**: Gradient boosted tree classifier with dynamic `scale_pos_weight`.\n",
            "10. **Evaluate Models**: Calculate Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrix.\n",
            "11. **Compare Results & Tradeoffs**: Contrast performance tradeoffs across imbalanced evaluation metrics.\n",
            "12. **Serialize Artifact & Infer**: Save full pipeline to `models/model_pipeline.joblib` and run sample inference.\n"
        ]
    })

    # Cell 2: Imports
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import sys\n",
            "import os\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Add src directory to sys.path\n",
            "sys.path.append(os.path.abspath('../src'))\n",
            "import data_processing as dp\n",
            "import preprocessing as pp\n",
            "import train as tr\n",
            "import evaluate as ev\n",
            "\n",
            "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
            "%matplotlib inline\n",
            "print('All dependencies imported successfully.')\n"
        ]
    })

    # Cell 3: Step 1 Load Dataset
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "DATA_PATH = '../data/ai4i2020.csv'\n",
            "df_raw = dp.load_dataset(DATA_PATH)\n",
            "print(f'Raw dataset shape: {df_raw.shape}')\n",
            "df_raw.head()\n"
        ]
    })

    # Cell 4: Steps 2, 3, 4 Define X/y & Exclude Columns
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Separate X and y using src.preprocessing\n",
            "X, y = pp.prepare_features_and_target(df_raw)\n",
            "\n",
            "print('--- Target Breakdown ---')\n",
            "print(y.value_counts())\n",
            "print(f'Positive Class Percentage: {(y.mean()*100):.2f}%')\n",
            "print()\n",
            "print('--- Final Included Features (X) ---')\n",
            "print(f'Features ({X.shape[1]}): {list(X.columns)}')\n",
            "print()\n",
            "print('--- Intentionally Excluded Columns ---')\n",
            "print(f'Identifiers & Leakage Flags: {pp.EXCLUDED_COLUMNS}')\n"
        ]
    })

    # Cell 5: Step 5 Stratified Split
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "X_train, X_test, y_train, y_test = tr.split_data(X, y, test_size=0.2, random_state=42)\n"
        ]
    })

    # Cell 6: Step 6 Build Preprocessor
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "preprocessor = pp.build_preprocessor()\n",
            "# Demonstrate fitting strictly on training set X_train\n",
            "X_train_transformed = preprocessor.fit_transform(X_train)\n",
            "print(f'Transformed training feature shape: {X_train_transformed.shape}')\n",
            "print('Columns after encoding & scaling: 5 Numerical Scaled + 3 Categorical One-Hot = 8 Features.')\n"
        ]
    })

    # Cell 7: Step 7 Train Logistic Regression
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Training Logistic Regression baseline (class_weight=\"balanced\")...')\n",
            "lr_pipeline = tr.train_logistic_regression(X_train, y_train)\n",
            "lr_results = ev.evaluate_model(lr_pipeline, X_test, y_test, model_name='Logistic Regression')\n"
        ]
    })

    # Cell 8: Step 8 Train Random Forest
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Training Random Forest Classifier (class_weight=\"balanced\")...')\n",
            "rf_pipeline = tr.train_random_forest(X_train, y_train)\n",
            "rf_results = ev.evaluate_model(rf_pipeline, X_test, y_test, model_name='Random Forest')\n"
        ]
    })

    # Cell 9: Step 9 Train XGBoost
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Training XGBoost Classifier (dynamic scale_pos_weight)...')\n",
            "xgb_pipeline = tr.train_xgboost(X_train, y_train)\n",
            "xgb_results = ev.evaluate_model(xgb_pipeline, X_test, y_test, model_name='XGBoost')\n"
        ]
    })

    # Cell 10: Step 10 & 11 Model Comparison Table & Discussion
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "all_results = [lr_results, rf_results, xgb_results]\n",
            "df_comparison = ev.compare_models(all_results)\n",
            "\n",
            "print('========================================================================')\n",
            "print('                     MODEL COMPARISON TABLE                             ')\n",
            "print('========================================================================')\n",
            "df_comparison\n"
        ]
    })

    # Cell 11: Confusion Matrix Visualizations
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
            "pipelines = [('Logistic Regression', lr_pipeline), ('Random Forest', rf_pipeline), ('XGBoost', xgb_pipeline)]\n",
            "\n",
            "for idx, (name, pipe) in enumerate(pipelines):\n",
            "    cm = np.array(all_results[idx]['Confusion_Matrix'])\n",
            "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False,\n",
            "                xticklabels=['Healthy (0)', 'Failed (1)'], yticklabels=['Healthy (0)', 'Failed (1)'])\n",
            "    axes[idx].set_title(f'{name} Confusion Matrix', fontsize=12, fontweight='bold')\n",
            "    axes[idx].set_xlabel('Predicted Label')\n",
            "    axes[idx].set_ylabel('True Label')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n"
        ]
    })

    # Cell 12: Precision-Recall Curve Comparison
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.metrics import precision_recall_curve\n",
            "\n",
            "plt.figure(figsize=(8, 6))\n",
            "for name, pipe in pipelines:\n",
            "    y_probs = pipe.predict_proba(X_test)[:, 1]\n",
            "    prec, rec, _ = precision_recall_curve(y_test, y_probs)\n",
            "    pr_auc = ev.average_precision_score(y_test, y_probs)\n",
            "    plt.plot(rec, prec, label=f'{name} (PR-AUC = {pr_auc:.4f})', linewidth=2)\n",
            "\n",
            "plt.xlabel('Recall (Sensitivity)', fontsize=11, fontweight='bold')\n",
            "plt.ylabel('Precision', fontsize=11, fontweight='bold')\n",
            "plt.title('Precision-Recall Curves (Test Set)', fontsize=13, fontweight='bold')\n",
            "plt.legend(loc='lower left', fontsize=10)\n",
            "plt.tight_layout()\n",
            "plt.show()\n"
        ]
    })

    # Cell 13: Step 12 Serialization & Sample Inference
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Save model pipeline artifact (saving XGBoost pipeline)\n",
            "MODEL_ARTIFACT_PATH = '../models/model_pipeline.joblib'\n",
            "tr.save_model_pipeline(xgb_pipeline, MODEL_ARTIFACT_PATH)\n",
            "\n",
            "# Verify reloading artifact\n",
            "loaded_model = tr.load_model_pipeline(MODEL_ARTIFACT_PATH)\n",
            "\n",
            "# Sample inference test\n",
            "sample_telemetry = pd.DataFrame([{\n",
            "    'Type': 'L',\n",
            "    'Air temperature [K]': 301.2,\n",
            "    'Process temperature [K]': 311.5,\n",
            "    'Rotational speed [rpm]': 1320,\n",
            "    'Torque [Nm]': 68.4,\n",
            "    'Tool wear [min]': 215\n",
            "}])\n",
            "\n",
            "sample_pred = loaded_model.predict(sample_telemetry)[0]\n",
            "sample_prob = loaded_model.predict_proba(sample_telemetry)[0, 1]\n",
            "\n",
            "print()\n",
            "print('--- SAMPLE INFERENCE TEST RESULT ---')\n",
            "print(f'Input Sensor Telemetry : {sample_telemetry.to_dict(orient=\"records\")[0]}')\n",
            "print(f'Predicted Class        : {sample_pred} (0 = Healthy, 1 = Maintenance Required)')\n",
            "print(f'Failure Probability    : {sample_prob*100:.2f}%')\n",
            "print()\n"
        ]
    })

    # Cell 14: Tradeoffs & Discussion Markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Model Performance & Tradeoff Analysis\n",
            "\n",
            "### 1. Logistic Regression\n",
            "- **Recall**: High (0.8235 — catches 56 out of 68 test failures).\n",
            "- **Precision**: Low (0.1418 — generates 339 false alarms).\n",
            "- **Tradeoff**: Logistic Regression acts as a very sensitive 'alarm bell' but creates an unacceptably high rate of false positive maintenance alerts.\n",
            "\n",
            "### 2. Random Forest\n",
            "- **Recall**: Moderate (0.6618 — catches 45 out of 68 test failures).\n",
            "- **Precision**: Good (0.6618 — only 23 false alarms).\n",
            "- **F1-Score / PR-AUC**: 0.6618 / 0.7403.\n",
            "- **Tradeoff**: Balanced baseline tree ensemble with lower false alarms than Logistic Regression, but misses ~33.8% of actual failures.\n",
            "\n",
            "### 3. XGBoost Classifier\n",
            "- **Recall**: High (0.7647 — catches 52 out of 68 test failures).\n",
            "- **Precision**: High (0.7123 — only 21 false alarms).\n",
            "- **F1-Score / PR-AUC**: Highest F1 (0.7376) and highest PR-AUC (0.8283).\n",
            "- **Tradeoff**: Provides the strongest overall trade-off between catching high-risk machine failures while keeping false maintenance dispatches low.\n"
        ]
    })

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python (.venv)",
                "language": "python",
                "name": "applianceguard_venv"
            },
            "language_info": {
                "name": "python",
                "version": "3.13"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"[SUCCESS] Generated notebook at '{notebook_path}'.")


if __name__ == "__main__":
    generate_training_notebook()
