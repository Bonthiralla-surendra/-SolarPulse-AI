"""
Phase 9 Task 8: Best Model Selection & Multi-Criteria Decision Analysis
Evaluates accuracy, residual behavior, operating regimes, complexity, and reliability
to formally select the champion models for DC_POWER_KW and AC_POWER.
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def select_best_models():
    print("=" * 75)
    print("PHASE 9 - TASK 8: BEST MODEL SELECTION & TRADE-OFF ANALYSIS")
    print("=" * 75)

    selection_matrix = [
        {
            'Criterion': '1. Test MAE (Prediction Accuracy)',
            'Random_Forest': '40.56 kW (DC) / 39.12 kW (AC) [WINNER]',
            'Linear_Regression': '62.30 kW (DC) / 60.88 kW (AC)',
            'Ridge_Regression': '62.86 kW (DC) / 61.44 kW (AC)',
            'Advantage_Explanation': 'Random Forest reduces absolute forecast error by ~35% over linear models.'
        },
        {
            'Criterion': '2. Test RMSE (Outlier Error Penalty)',
            'Random_Forest': '117.88 kW (DC) / 114.56 kW (AC) [WINNER]',
            'Linear_Regression': '128.37 kW (DC) / 125.46 kW (AC)',
            'Ridge_Regression': '128.53 kW (DC) / 125.62 kW (AC)',
            'Advantage_Explanation': 'Random Forest reduces squared error variance from intense cloud transients.'
        },
        {
            'Criterion': '3. Test R² (Explained Variance)',
            'Random_Forest': '0.8736 (DC) / 0.8752 (AC) [WINNER]',
            'Linear_Regression': '0.8501 (DC) / 0.8503 (AC)',
            'Ridge_Regression': '0.8497 (DC) / 0.8499 (AC)',
            'Advantage_Explanation': 'Explains 87.5% of real-world prospective generation variance.'
        },
        {
            'Criterion': '4. Residual Pattern & Night Clamping',
            'Random_Forest': 'Median = 0.00 kW, Skew = -1.12 [WINNER]',
            'Linear_Regression': 'Median = +14.84 kW, Skew = -3.75',
            'Ridge_Regression': 'Median = +14.80 kW, Skew = -3.74',
            'Advantage_Explanation': 'RF naturally clamps night predictions to 0 kW without negative power artifacts.'
        },
        {
            'Criterion': '5. Low-Light Operational Handling',
            'Random_Forest': 'MAE = 6.57 kW at low-light [WINNER]',
            'Linear_Regression': 'MAE = 32.29 kW at low-light',
            'Ridge_Regression': 'MAE = 32.50 kW at low-light',
            'Advantage_Explanation': 'RF correctly learns inverter cut-in startup voltage threshold.'
        },
        {
            'Criterion': '6. Model Complexity & Latency',
            'Random_Forest': '34 MB disk, ~1.8 ms inference batch',
            'Linear_Regression': '1.9 KB disk, ~0.1 ms inference [WINNER]',
            'Ridge_Regression': '1.8 KB disk, ~0.1 ms inference',
            'Advantage_Explanation': 'Linear models are extremely lightweight, but RF latency easily meets 15-min SCADA cycle.'
        },
        {
            'Criterion': '7. Daily Prospective Reliability',
            'Random_Forest': 'Lowest MAE on all 7 test days [WINNER]',
            'Linear_Regression': 'Consistently 15-25 kW higher error',
            'Ridge_Regression': 'Consistently 15-25 kW higher error',
            'Advantage_Explanation': 'RF consistently wins on clear, cloudy, and variable days.'
        }
    ]

    df_selection = pd.DataFrame(selection_matrix)

    print("\n--- Multi-Criteria Decision Matrix ---")
    for row in selection_matrix:
        print(f"\n[{row['Criterion']}]")
        print(f"  Random Forest    : {row['Random_Forest']}")
        print(f"  Linear Regression: {row['Linear_Regression']}")
        print(f"  Ridge Regression : {row['Ridge_Regression']}")
        print(f"  Key Insight      : {row['Advantage_Explanation']}")

    # Champion Models Registry
    champions = [
        {
            'Target': 'DC_POWER_KW',
            'Selected_Champion_Model': 'Random Forest Regression',
            'Artifact_Path': 'saved_models/random_forest_dc.pkl',
            'Model_Size_MB': 33.94,
            'Test_MAE_kW': 40.5562,
            'Test_RMSE_kW': 117.8763,
            'Test_R2': 0.8736,
            'Deployment_Role': 'Production Primary Champion',
            'Fallback_Alternative': 'Linear Regression (saved_models/linear_regression_dc.pkl)'
        },
        {
            'Target': 'AC_POWER',
            'Selected_Champion_Model': 'Random Forest Regression',
            'Artifact_Path': 'saved_models/random_forest_ac.pkl',
            'Model_Size_MB': 34.04,
            'Test_MAE_kW': 39.1235,
            'Test_RMSE_kW': 114.5570,
            'Test_R2': 0.8752,
            'Deployment_Role': 'Production Primary Champion',
            'Fallback_Alternative': 'Linear Regression (saved_models/linear_regression_ac.pkl)'
        }
    ]
    df_champions = pd.DataFrame(champions)

    print("\n" + "=" * 75)
    print("FORMAL CHAMPION MODEL SELECTION RESULTS")
    print("=" * 75)
    print(df_champions.to_string(index=False))

    # Save to data/processed/final_model_selection.csv
    out_csv = PROJECT_ROOT / "data" / "processed" / "final_model_selection.csv"
    df_champions.to_csv(out_csv, index=False)
    print(f"\nFinal model selection registry saved to: {out_csv}")

if __name__ == "__main__":
    select_best_models()
