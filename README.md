# MaintenAI — AI-Powered Predictive Maintenance & Machine Health Intelligence

## Project Overview
**MaintenAI** is an AI-powered predictive maintenance application designed for home appliances and motor-driven equipment (such as washing machines, dryers, refrigerators, dishwashers, and HVAC compressors). **Predict machine failures before they happen.** The system evaluates operational sensor telemetry, predicts equipment failure probability, explains predictions using SHAP (SHapley Additive exPlanations), and provides actionable maintenance recommendations via a Streamlit dashboard.

---

## Problem Statement
Unexpected appliance failures lead to costly repairs, operational downtime, and potential safety hazards. Traditional maintenance relies on reactive repairs (fixing after breakdown) or fixed schedule maintenance (servicing regardless of actual wear). **MaintenAI** transitions maintenance to a **predictive intelligence model**, using sensor readings—such as operating temperatures, rotational speed, torque, and accumulated runtime wear—to flag imminent machine failure before breakdown occurs.

---

## Dataset Source & Description

### Dataset Source
- **Name**: UCI AI4I 2020 Predictive Maintenance Dataset
- **Source Repository**: Official [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (Dataset ID: 601)
- **Author/Creator**: Stephan Matzka, HTW Berlin (2020)
- **Local File Path**: `data/ai4i2020.csv`

> [!NOTE]
> This dataset is a public standard benchmark dataset representing industrial and motor-driven machine telemetry. It does **not** contain proprietary or confidential data from any single appliance manufacturer.

### Dataset Features & Structure
- **Total Records**: 10,000 observations
- **Total Attributes**: 14 columns

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `UDI` | Integer | Unique identifier (1 to 10,000) |
| `Product ID` | String | Variant identifier (e.g., `L47180`, `M14860`, `H29424`) |
| `Type` | Categorical | Quality variant: **L** (Low, 60%), **M** (Medium, 30%), **H** (High, 10%) |
| `Air temperature [K]` | Numerical (Float) | Ambient room temperature in Kelvin (~300 K) |
| `Process temperature [K]` | Numerical (Float) | Operational process temperature in Kelvin (~310 K) |
| `Rotational speed [rpm]` | Numerical (Integer) | Motor shaft rotation speed in RPM (~1500 RPM) |
| `Torque [Nm]` | Numerical (Float) | Motor torque load in Newton-meters (~40 Nm) |
| `Tool wear [min]` | Numerical (Integer) | Cumulative runtime wear minutes of component |
| **`Machine failure`** | **Binary Target** | **0 = Healthy (Normal), 1 = Failure (Maintenance Required)** |
| `TWF` | Binary Flag | Tool Wear Failure flag |
| `HDF` | Binary Flag | Heat Dissipation Failure flag |
| `PWF` | Binary Flag | Power Failure flag |
| `OSF` | Binary Flag | Overstrain Failure flag |
| `RNF` | Binary Flag | Random Failure flag |

---

## Current Milestone Status

### Milestone 1: Project Setup, Dataset Acquisition, & Exploratory Data Analysis (EDA) — COMPLETED
- [x] Isolated Python virtual environment setup (`.venv/`).
- [x] Project structure initialization with modular subdirectories (`data/`, `notebooks/`, `src/`, `models/`, `app/`).
- [x] Automated dataset download script (`src/download_dataset.py`) fetching from official UCI repository and verifying 10,000 rows.
- [x] Reusable data processing module (`src/data_processing.py`) providing loading, validation, missing value, and column typing functions.
- [x] Comprehensive EDA Jupyter notebook (`notebooks/01_data_exploration.ipynb`) with target analysis, sensor distributions, boxplots, correlation heatmaps, binned failure rate plots, and initial empirical findings.
- [x] Version control with `.gitignore` and initial Git commit (`feat: complete milestone 1 data acquisition and EDA`).

---

## Technology Stack (Milestone 1)
- **Python**: 3.13+
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning Utilities**: Scikit-Learn
- **Visualization**: Matplotlib, Seaborn
- **Development Environment**: Jupyter Notebook
- **Version Control**: Git

---

## Current Project Structure
```
applianceguard-ai/
├── .git/                       # Git Repository
├── .venv/                      # Isolated Python Virtual Environment
├── data/                       # Raw & Processed Dataset Storage
│   └── ai4i2020.csv            # Downloaded UCI AI4I 2020 Dataset
├── notebooks/                  # Jupyter Analysis Notebooks
│   └── 01_data_exploration.ipynb # Milestone 1 EDA & Data Quality Notebook
├── src/                        # Reusable Python Source Code
│   ├── __init__.py
│   ├── data_processing.py      # Core data loading & validation functions
│   ├── download_dataset.py     # Automated UCI dataset downloader & verifier
│   └── create_notebook.py      # Notebook generation utility
├── models/                     # Placeholder for trained models (Milestone 2+)
├── app/                        # Placeholder for Streamlit UI Dashboard (Milestone 3+)
├── .gitignore                  # Git Ignore Specifications
├── requirements.txt            # Python Dependencies
└── README.md                   # Project Documentation
```

---

## How to Set Up and Run

### 1. Prerequisites
Ensure Python 3.10+ is installed on your system.

### 2. Virtual Environment Setup
Open a terminal in the project root directory (`applianceguard-ai/`):

```bash
# Create the virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# Linux / macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required dependencies inside `.venv`:

```bash
python -m pip install -r requirements.txt
```

### 4. Download and Verify Dataset
Run the acquisition script to download the official dataset into `data/ai4i2020.csv`:

```bash
python src/download_dataset.py
```

### 5. Run Data Exploration Notebook
Launch Jupyter Notebook to view and interact with the EDA notebook:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```
Or execute notebook headlessly:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_data_exploration.ipynb --inplace
```
