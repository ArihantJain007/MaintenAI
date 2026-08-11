"""
Verification script for src/data_processing.py
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.data_processing as dp


def run_verification():
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai4i2020.csv")
    print(f"Loading dataset from: {dataset_path}")
    df = dp.load_dataset(dataset_path)
    
    summary = dp.validate_dataset(df)
    print("\n--- Validation Summary ---")
    for key, val in summary.items():
        if key != "data_types":
            print(f"{key:20s}: {val}")
        else:
            print(f"{key:20s}: {len(val)} column dtypes recorded.")
            
    col_types = dp.identify_column_types(df)
    print("\n--- Column Types ---")
    print(f"Numerical ({len(col_types['numerical'])}): {col_types['numerical']}")
    print(f"Categorical ({len(col_types['categorical'])}): {col_types['categorical']}")

    missing_df = dp.get_missing_values(df)
    print("\n--- Missing Values Summary ---")
    print(missing_df)
    print("\n[PASSED] All data_processing functions executed cleanly!")


if __name__ == "__main__":
    run_verification()
