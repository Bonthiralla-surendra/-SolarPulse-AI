"""
correlation_tests.py
--------------------
Module for parametric (Pearson) and non-parametric (Spearman) correlation analysis,
significance testing, and large-sample sensitivity analysis.

Author: Solar Power Generation Team
Phase: 5 - Statistical Analysis and Hypothesis Testing
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASTER_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "merged_solar_generation.csv"


def run_correlation_significance_tests(
    data_path: Path = MASTER_DATA_PATH, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Perform formal hypothesis testing for correlation:
    - Null Hypothesis (H0): rho = 0 (No linear/monotonic relationship)
    - Alternative Hypothesis (H1): rho != 0 (Statistically significant relationship)
    
    Computes:
    - Pearson r (linear correlation) and two-tailed p-value
    - Spearman rho (rank monotonic correlation) and two-tailed p-value
    - Statistical decision at alpha = 0.05
    """
    df = pd.read_csv(data_path)
    clean_df = df.dropna(subset=["IRRADIATION"])

    pairs = [
        ("IRRADIATION", "AC_POWER"),
        ("IRRADIATION", "DC_POWER"),
        ("MODULE_TEMPERATURE", "AC_POWER"),
        ("MODULE_TEMPERATURE", "DC_POWER"),
        ("AMBIENT_TEMPERATURE", "AC_POWER"),
        ("AMBIENT_TEMPERATURE", "DC_POWER"),
        ("DC_POWER", "AC_POWER"),
    ]

    records = []
    for x_col, y_col in pairs:
        x_vals = clean_df[x_col]
        y_vals = clean_df[y_col]
        
        # 1. Pearson parametric test
        pr_r, pr_p = stats.pearsonr(x_vals, y_vals)
        
        # 2. Spearman non-parametric rank test
        sp_r, sp_p = stats.spearmanr(x_vals, y_vals)
        
        decision = "Reject H0 (Statistically Significant)" if pr_p < alpha else "Fail to Reject H0"

        records.append({
            "variable_x": x_col,
            "variable_y": y_col,
            "sample_size": len(clean_df),
            "pearson_r": round(float(pr_r), 4),
            "pearson_p_value": float(pr_p),
            "spearman_rho": round(float(sp_r), 4),
            "spearman_p_value": float(sp_p),
            "alpha": alpha,
            "decision": decision,
            "correlation_strength": "Very Strong" if abs(pr_r) >= 0.8 else ("Strong" if abs(pr_r) >= 0.6 else "Moderate"),
        })

    results_df = pd.DataFrame(records)
    return results_df


if __name__ == "__main__":
    results = run_correlation_significance_tests()
    print("=" * 105)
    print(" PHASE 5: CORRELATION SIGNIFICANCE TESTING RESULTS (Alpha = 0.05)")
    print("=" * 105)
    print(results.to_string(index=False))
