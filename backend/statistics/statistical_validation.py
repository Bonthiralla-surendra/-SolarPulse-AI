"""
statistical_validation.py
-------------------------
Module for validating the master solar dataset prior to formal statistical testing
and hypothesis analysis.

Author: Solar Power Generation Team
Phase: 5 - Statistical Analysis and Hypothesis Testing
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASTER_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "merged_solar_generation.csv"


def load_and_validate_for_statistics(
    data_path: Path = MASTER_DATA_PATH
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load the master dataset and verify all prerequisites for rigorous statistical testing:
    1. Confirm file existence and readability.
    2. Enforce ISO datetime parsing.
    3. Categorize numerical vs categorical/discrete attributes.
    4. Validate missing value counts and duplicate status.
    5. Check numerical boundaries and temporal monotonicity.
    
    Parameters
    ----------
    data_path : Path
        Path to merged_solar_generation.csv.
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Verified DataFrame and comprehensive statistical audit dictionary.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Master dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])

    numerical_cols = [
        "DC_POWER",
        "AC_POWER",
        "DAILY_YIELD",
        "TOTAL_YIELD",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
    ]
    categorical_cols = ["PLANT_ID", "SOURCE_KEY"]

    # Missing value audit
    missing_counts = df.isna().sum().to_dict()
    total_missing = int(df.isna().sum().sum())

    # Exact duplicates audit
    exact_duplicates = int(df.duplicated().sum())
    composite_key_duplicates = int(
        df.duplicated(subset=["PLANT_ID", "SOURCE_KEY", "DATE_TIME"]).sum()
    )

    # Range and boundary check
    negative_counts = {col: int((df[col] < 0).sum()) for col in numerical_cols}

    audit = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "plant_counts": df["PLANT_ID"].value_counts().to_dict(),
        "unique_inverters": int(df["SOURCE_KEY"].nunique()),
        "time_start": str(df["DATE_TIME"].min()),
        "time_end": str(df["DATE_TIME"].max()),
        "total_days": (df["DATE_TIME"].max() - df["DATE_TIME"].min()).days,
        "is_chronological": bool(df["DATE_TIME"].is_monotonic_increasing),
        "missing_counts": missing_counts,
        "total_missing_cells": total_missing,
        "exact_duplicates": exact_duplicates,
        "composite_key_duplicates": composite_key_duplicates,
        "negative_counts": negative_counts,
        "statistical_readiness": "PASSED" if exact_duplicates == 0 and sum(negative_counts.values()) == 0 else "FAILED",
    }

    return df, audit


if __name__ == "__main__":
    df, audit = load_and_validate_for_statistics()
    print("=" * 70)
    print(" PHASE 5: STATISTICAL PRE-ANALYSIS VALIDATION AUDIT")
    print("=" * 70)
    for k, v in audit.items():
        print(f"  {k:<28}: {v}")
