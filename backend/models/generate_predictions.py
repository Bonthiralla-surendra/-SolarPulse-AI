"""
Sample Predictions and Residual Evaluation Module
Generates structured comparison tables across solar operational regimes for DC and AC power models.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.train_dc_model import train_dc_linear_regression
from backend.models.train_ac_model import train_ac_linear_regression

def run_prediction_samples():
    print("=" * 70)
    print("TASK 9: SAMPLE PREDICTION COMPARISONS ACROSS SOLAR REGIMES")
    print("=" * 70)

    # Train and retrieve test predictions
    dc_pipe, _, _, X_test_dc, y_test_dc, dc_pred = train_dc_linear_regression()
    ac_pipe, _, _, X_test_ac, y_test_ac, ac_pred = train_ac_linear_regression()

    # Load test metadata (date_time, plant, inverter)
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    from backend.models.model_utils import split_chronological_data
    df = pd.read_csv(data_path)
    _, test_df = split_chronological_data(df)
    test_df = test_df.reset_index(drop=True)

    # Convert DATE_TIME to string for exact string filtering
    test_dt_str = test_df['DATE_TIME'].astype(str)

    # 1. DC Power Predictions Table
    dc_results = pd.DataFrame({
        'DATE_TIME': test_dt_str,
        'Plant': test_df['PLANT_ID'].map({4135001: 'Plant 1', 4136001: 'Plant 2'}),
        'Inverter': test_df['SOURCE_KEY'].str[:8],
        'IRRADIATION': test_df['IRRADIATION'].round(3),
        'Actual_DC_kW': y_test_dc.round(2).values,
        'Predicted_DC_kW': np.round(dc_pred, 2),
        'Error_kW': np.round(y_test_dc.values - dc_pred, 2)
    })

    # 2. AC Power Predictions Table
    ac_results = pd.DataFrame({
        'DATE_TIME': test_dt_str,
        'Plant': test_df['PLANT_ID'].map({4135001: 'Plant 1', 4136001: 'Plant 2'}),
        'Inverter': test_df['SOURCE_KEY'].str[:8],
        'IRRADIATION': test_df['IRRADIATION'].round(3),
        'Actual_AC_kW': y_test_ac.round(2).values,
        'Predicted_AC_kW': np.round(ac_pred, 2),
        'Error_kW': np.round(y_test_ac.values - ac_pred, 2)
    })

    # Sample specific times on June 11, 2020 (first test day)
    target_times = [
        ('07:30:00', 'Early Morning Ramp (Low Sun)'),
        ('12:15:00', 'Solar Noon Peak (High Sun)'),
        ('16:45:00', 'Afternoon Decline (Moderate Sun)'),
        ('23:00:00', 'Astronomical Night (Zero Sun)')
    ]

    print("\n" + "=" * 70)
    print("A. DC_POWER PREDICTION COMPARISON TABLE (Sampled Inverters)")
    print("=" * 70)
    for t_str, desc in target_times:
        subset = dc_results[dc_results['DATE_TIME'].str.endswith(t_str)].head(3)
        print(f"\n--- Regime: {desc} (Time: {t_str}) ---")
        print(subset[['DATE_TIME', 'Plant', 'IRRADIATION', 'Actual_DC_kW', 'Predicted_DC_kW', 'Error_kW']].to_string(index=False))

    print("\n" + "=" * 70)
    print("B. AC_POWER PREDICTION COMPARISON TABLE (Sampled Inverters)")
    print("=" * 70)
    for t_str, desc in target_times:
        subset = ac_results[ac_results['DATE_TIME'].str.endswith(t_str)].head(3)
        print(f"\n--- Regime: {desc} (Time: {t_str}) ---")
        print(subset[['DATE_TIME', 'Plant', 'IRRADIATION', 'Actual_AC_kW', 'Predicted_AC_kW', 'Error_kW']].to_string(index=False))

    return dc_results, ac_results

if __name__ == "__main__":
    run_prediction_samples()
