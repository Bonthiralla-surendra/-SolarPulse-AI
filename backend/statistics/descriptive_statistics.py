"""
descriptive_statistics.py
-------------------------
Module for comprehensive parametric and non-parametric descriptive statistics,
moments of distribution, central tendencies, and dispersion metrics.

Author: Solar Power Generation Team
Phase: 5 - Statistical Analysis and Hypothesis Testing
"""

from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASTER_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "merged_solar_generation.csv"


def calculate_descriptive_statistics(
    data_path: Path = MASTER_DATA_PATH
) -> pd.DataFrame:
    """
    Compute full descriptive statistics for all numerical features in the master dataset:
    - Central Tendency: Mean, Median, Mode (with frequency)
    - Dispersion: Variance, Standard Deviation, Range, Interquartile Range (IQR)
    - Quartiles: Q1 (25th), Q3 (75th)
    - Shape: Fisher-Pearson Skewness, Kurtosis
    
    Parameters
    ----------
    data_path : Path
        Path to merged_solar_generation.csv.
        
    Returns
    -------
    pd.DataFrame
        Complete descriptive summary table.
    """
    df = pd.read_csv(data_path)
    numerical_cols = [
        "DC_POWER",
        "AC_POWER",
        "DAILY_YIELD",
        "TOTAL_YIELD",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
    ]

    records = []
    for col in numerical_cols:
        s = df[col].dropna()
        n = len(s)
        mean_val = float(s.mean())
        median_val = float(s.median())
        
        # Mode calculation via scipy
        mode_res = stats.mode(s, keepdims=True)
        mode_val = float(mode_res.mode[0])
        mode_count = int(mode_res.count[0])
        mode_pct = round((mode_count / n) * 100, 2)
        
        var_val = float(s.var(ddof=1)) # sample variance (N-1)
        std_val = float(s.std(ddof=1)) # sample std
        min_val = float(s.min())
        max_val = float(s.max())
        range_val = max_val - min_val
        
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr_val = q3 - q1
        
        skew_val = float(s.skew())
        kurt_val = float(s.kurtosis()) # excess kurtosis (0 for normal)

        records.append({
            "variable": col,
            "count": n,
            "mean": round(mean_val, 2),
            "median": round(median_val, 2),
            "mode": round(mode_val, 2),
            "mode_frequency_pct": mode_pct,
            "variance": round(var_val, 2),
            "std_dev": round(std_val, 2),
            "min": round(min_val, 2),
            "max": round(max_val, 2),
            "range": round(range_val, 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr_val, 2),
            "skewness": round(skew_val, 2),
            "kurtosis": round(kurt_val, 2),
        })

    summary_df = pd.DataFrame(records)
    return summary_df


if __name__ == "__main__":
    stats_df = calculate_descriptive_statistics()
    print("=" * 100)
    print(" PHASE 5: COMPREHENSIVE DESCRIPTIVE STATISTICAL ANALYSIS")
    print("=" * 100)
    print(stats_df.to_string(index=False))
