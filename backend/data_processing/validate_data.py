"""
validate_data.py
----------------
Module for validating processed solar power generation datasets.
Compares raw and cleaned datasets, verifies data integrity, and generates
before-and-after audit reports.

Author: Solar Power Generation Team
Phase: 2 - Data Cleaning and Preprocessing
"""

from pathlib import Path
import sys
from typing import Dict, Any, List
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_FILES = {
    "plant_1_generation": "cleaned_generation_plant1.csv",
    "plant_1_weather": "cleaned_weather_plant1.csv",
    "plant_2_generation": "cleaned_generation_plant2.csv",
    "plant_2_weather": "cleaned_weather_plant2.csv",
}


def load_processed_datasets(directory: Path = PROCESSED_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """
    Load all processed CSV files and parse their standardized timestamps.
    """
    dfs = {}
    for key, filename in EXPECTED_FILES.items():
        file_path = directory / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Processed file not found: {file_path}")
        df = pd.read_csv(file_path)
        # Parse standardized ISO datetime
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
        dfs[key] = df
    return dfs


def generate_before_after_comparison(
    raw_dfs: Dict[str, pd.DataFrame], processed_dfs: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Generate a before-and-after data quality audit table.
    """
    metrics = []
    for key in EXPECTED_FILES.keys():
        raw_df = raw_dfs[key]
        proc_df = processed_dfs[key]
        
        # Datetime status
        raw_dt_type = str(raw_df["DATE_TIME"].dtype)
        proc_dt_type = str(proc_df["DATE_TIME"].dtype)
        
        metrics.append({
            "dataset": key,
            "raw_rows": len(raw_df),
            "cleaned_rows": len(proc_df),
            "rows_retained_pct": round((len(proc_df) / len(raw_df)) * 100, 2),
            "raw_cols": len(raw_df.columns),
            "cleaned_cols": len(proc_df.columns),
            "raw_missing": int(raw_df.isna().sum().sum()),
            "cleaned_missing": int(proc_df.isna().sum().sum()),
            "raw_exact_dups": int(raw_df.duplicated().sum()),
            "cleaned_exact_dups": int(proc_df.duplicated().sum()),
            "raw_timestamp_type": raw_dt_type,
            "cleaned_timestamp_type": proc_dt_type,
            "validation_status": "PASSED" if (
                len(raw_df) == len(proc_df)
                and proc_df.isna().sum().sum() == 0
                and proc_df.duplicated().sum() == 0
                and "datetime64" in proc_dt_type
            ) else "FAILED"
        })
        
    return pd.DataFrame(metrics)


if __name__ == "__main__":
    from backend.data_processing.load_data import load_all_raw_datasets
    
    print("=" * 70)
    print(" DATA VALIDATION AUDIT")
    print("=" * 70)
    
    raw_datasets = load_all_raw_datasets()
    processed_datasets = load_processed_datasets()
    
    comparison_table = generate_before_after_comparison(raw_datasets, processed_datasets)
    print("\nBefore-and-After Comparison Table:")
    print(comparison_table.to_string(index=False))
