"""
Dataset Downloader and Verifier for ApplianceGuard AI
Downloads the official UCI AI4I 2020 Predictive Maintenance Dataset
from the UCI Machine Learning Repository and verifies dataset integrity.
"""

import os
import zipfile
import io
import urllib.request
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATA_SET_PATH = os.path.join(DATA_DIR, "ai4i2020.csv")

# UCI Machine Learning Repository URLs for AI4I 2020 Predictive Maintenance Dataset (ID 601)
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
UCI_RAW_CSV_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"


def download_uci_dataset(target_path: str = DATA_SET_PATH) -> str:
    """
    Downloads the AI4I 2020 Predictive Maintenance Dataset from official UCI Repository.

    Parameters:
    -----------
    target_path : str
        Target destination file path for ai4i2020.csv.

    Returns:
    --------
    str
        Path to the saved CSV file.
    """
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    if os.path.exists(target_path):
        print(f"[INFO] Dataset file already exists at '{target_path}'. Verifying content...")
    else:
        print("[INFO] Downloading UCI AI4I 2020 Predictive Maintenance Dataset...")
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

        try:
            # Try raw CSV download first
            print(f"[FETCH] Attempting download from: {UCI_RAW_CSV_URL}")
            req = urllib.request.Request(UCI_RAW_CSV_URL, headers=headers)
            with urllib.request.urlopen(req) as response:
                content = response.read()
                with open(target_path, 'wb') as f:
                    f.write(content)
            print(f"[SUCCESS] Downloaded raw CSV to '{target_path}'.")
        except Exception as e1:
            print(f"[WARNING] Raw CSV fetch failed ({e1}). Attempting ZIP fetch from {UCI_ZIP_URL}...")
            try:
                req = urllib.request.Request(UCI_ZIP_URL, headers=headers)
                with urllib.request.urlopen(req) as response:
                    zip_data = response.read()
                    with zipfile.ZipFile(io.BytesIO(zip_data)) as z:
                        # Locate CSV inside zip
                        csv_files = [f for f in z.namelist() if f.endswith('.csv')]
                        if csv_files:
                            z.extract(csv_files[0], path=DATA_DIR)
                            extracted_path = os.path.join(DATA_DIR, csv_files[0])
                            if extracted_path != target_path:
                                if os.path.exists(target_path):
                                    os.remove(target_path)
                                os.rename(extracted_path, target_path)
                            print(f"[SUCCESS] Extracted dataset to '{target_path}'.")
                        else:
                            raise FileNotFoundError("No CSV file found inside the downloaded ZIP archive.")
            except Exception as e2:
                raise RuntimeError(f"Failed to download dataset from UCI repository: {e2}")

    # Verification
    df = pd.read_csv(target_path)
    print("=" * 60)
    print("DATASET INTEGRITY & VERIFICATION REPORT")
    print("=" * 60)
    print(f"Dataset Path      : {os.path.abspath(target_path)}")
    print(f"Dataset File Size : {os.path.getsize(target_path) / 1024:.2f} KB")
    print(f"Total Rows        : {df.shape[0]}")
    print(f"Total Columns     : {df.shape[1]}")
    print("Column List:")
    for idx, col in enumerate(df.columns, 1):
        print(f"  {idx:2d}. {col}")
    
    expected_cols = ["UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
                     "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure"]
    
    missing_expected = [c for c in expected_cols if c not in df.columns]
    if missing_expected:
        raise ValueError(f"[ERROR] Missing expected columns: {missing_expected}")
    
    print(f"Target Column     : 'Machine failure'")
    print(f"Target Value Counts:\n{df['Machine failure'].value_counts().to_string()}")
    failure_rate = (df['Machine failure'].mean()) * 100
    print(f"Failure Rate      : {failure_rate:.2f}%")
    print("=" * 60)
    print("[VERIFIED] Dataset structure and content verified successfully.")

    return target_path


if __name__ == "__main__":
    download_uci_dataset()
