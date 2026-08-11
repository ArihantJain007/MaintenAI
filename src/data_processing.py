"""
Data Processing Module for ApplianceGuard AI
Provides reusable utility functions for loading datasets, basic data validation,
identifying missing values, and classifying feature column dtypes.
"""

import os
from typing import Dict, List, Any
import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Loads a dataset from a CSV file into a Pandas DataFrame.

    Parameters:
    -----------
    file_path : str
        Path to the CSV dataset file.

    Returns:
    --------
    pd.DataFrame
        Loaded dataset as a Pandas DataFrame.

    Raises:
    -------
    FileNotFoundError
        If the specified file path does not exist.
    ValueError
        If the file format is invalid or cannot be read.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at path: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
        print(f"[SUCCESS] Dataset loaded successfully from '{file_path}'. Shape: {df.shape}")
        return df
    except Exception as e:
        raise ValueError(f"Failed to read dataset from '{file_path}': {str(e)}")


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Performs basic data validation checks on a Pandas DataFrame.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to validate.

    Returns:
    --------
    Dict[str, Any]
        Dictionary containing key structural metrics (num_rows, num_cols,
        total_missing, duplicate_rows, columns, data_types).
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a valid Pandas DataFrame.")

    num_rows, num_cols = df.shape
    total_missing = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    
    validation_summary = {
        "num_rows": num_rows,
        "num_cols": num_cols,
        "total_missing": total_missing,
        "duplicate_rows": duplicate_rows,
        "columns": list(df.columns),
        "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()}
    }
    
    return validation_summary


def get_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies missing values for each column in the DataFrame.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to analyze.

    Returns:
    --------
    pd.DataFrame
        DataFrame listing missing count and percentage for each column with missing values.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a valid Pandas DataFrame.")

    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    
    missing_df = pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percentage": missing_percent.round(2)
    })
    
    # Sort descending by missing count
    missing_df = missing_df.sort_values(by="Missing_Count", ascending=False)
    return missing_df


def identify_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Identifies and categorizes numerical and categorical columns in the DataFrame.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to inspect.

    Returns:
    --------
    Dict[str, List[str]]
        Dictionary with keys 'numerical' and 'categorical' listing respective column names.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a valid Pandas DataFrame.")

    numerical_cols = list(df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns)
    categorical_cols = list(df.select_dtypes(include=['object', 'category', 'bool', 'string']).columns)

    return {
        "numerical": numerical_cols,
        "categorical": categorical_cols
    }
