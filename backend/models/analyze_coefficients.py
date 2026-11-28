"""
Model Coefficient Extraction and Interpretation Module
Extracts standardized and unstandardized coefficients for DC and AC power models.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    INPUT_FEATURES,
    extract_model_coefficients
)
from backend.models.train_dc_model import train_dc_linear_regression
from backend.models.train_ac_model import train_ac_linear_regression

def run_coefficient_analysis():
    print("=" * 70)
    print("TASK 8: LINEAR REGRESSION COEFFICIENTS ANALYSIS")
    print("=" * 70)

    # 1. Train DC model and extract coefficients
    dc_pipe, _, _, _, _, _ = train_dc_linear_regression()
    dc_coef_df, dc_raw_intercept, dc_std_intercept = extract_model_coefficients(dc_pipe, INPUT_FEATURES)

    # 2. Train AC model and extract coefficients
    ac_pipe, _, _, _, _, _ = train_ac_linear_regression()
    ac_coef_df, ac_raw_intercept, ac_std_intercept = extract_model_coefficients(ac_pipe, INPUT_FEATURES)

    # Combine into a unified comparison table
    combined = pd.DataFrame({
        'Feature': INPUT_FEATURES,
        'DC_Std_Coef': dc_coef_df['Standardized_Coefficient'],
        'DC_Physical_Coef': dc_coef_df['Physical_Coefficient'],
        'AC_Std_Coef': ac_coef_df['Standardized_Coefficient'],
        'AC_Physical_Coef': ac_coef_df['Physical_Coefficient'],
        'Physical_Unit': [
            'kW per (kW/m²)',
            'kW per (kW/m²)',
            'kW per °C',
            'kW per °C',
            'kW per °C',
            'kW per interaction unit',
            'kW per hour',
            'kW per unit sin',
            'kW per unit cos',
            'kW (binary step)',
            'kW (Plant 2 offset)',
            'kW per calendar day'
        ]
    })

    print("\n--- 1. Intercepts (Baseline Prediction when features = 0) ---")
    print(f"DC Model: Standardized Intercept = {dc_std_intercept:.2f} kW | Physical Unstandardized Intercept = {dc_raw_intercept:.2f} kW")
    print(f"AC Model: Standardized Intercept = {ac_std_intercept:.2f} kW | Physical Unstandardized Intercept = {ac_raw_intercept:.2f} kW")

    print("\n--- 2. Coefficient Comparison Table (Standardized vs Physical Units) ---")
    print(combined.to_string(index=False))

    print("\n--- 3. Top Driving Features Ranked by Absolute Standardized Weight (AC Model) ---")
    ranked_ac = combined.assign(Abs_AC_Std=combined['AC_Std_Coef'].abs()).sort_values(by='Abs_AC_Std', ascending=False)
    print(ranked_ac[['Feature', 'AC_Std_Coef', 'AC_Physical_Coef', 'Physical_Unit']].to_string(index=False))

    return combined, (dc_raw_intercept, ac_raw_intercept)

if __name__ == "__main__":
    run_coefficient_analysis()
