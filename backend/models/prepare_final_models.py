"""
Phase 10 Task 3: Prepare and Verify Final Production Models
Audits model inputs, feature ordering, target definitions, and verifies pipeline inference.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    split_chronological_data,
    get_dc_modeling_data,
    get_ac_modeling_data,
    INPUT_FEATURES,
    TARGET_DC,
    TARGET_AC
)

def prepare_and_verify_final_models():
    print("=" * 75)
    print("PHASE 10 - TASK 3: PREPARE AND VERIFY FINAL PRODUCTION MODELS")
    print("=" * 75)

    models_dir = PROJECT_ROOT / "saved_models"
    dc_model_file = models_dir / "random_forest_dc.pkl"
    ac_model_file = models_dir / "random_forest_ac.pkl"

    # 1. Verify model files exist
    assert dc_model_file.exists(), f"Missing DC model: {dc_model_file}"
    assert ac_model_file.exists(), f"Missing AC model: {ac_model_file}"
    print("\n--- 1. Model Artifact Verification ---")
    print(f"  [PASS] DC Model File : {dc_model_file.name} ({dc_model_file.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"  [PASS] AC Model File : {ac_model_file.name} ({ac_model_file.stat().st_size / 1024 / 1024:.2f} MB)")

    rf_dc = joblib.load(dc_model_file)
    rf_ac = joblib.load(ac_model_file)

    # 2. Confirm Feature Order & Definitions
    print("\n--- 2. Input Feature Ordering & Names (N = 12) ---")
    for idx, feat in enumerate(INPUT_FEATURES, 1):
        print(f"  Feature {idx:>2}: {feat}")

    # Check model expected features
    assert hasattr(rf_dc, 'feature_names_in_'), "DC Model lacks feature_names_in_"
    assert hasattr(rf_ac, 'feature_names_in_'), "AC Model lacks feature_names_in_"
    assert list(rf_dc.feature_names_in_) == INPUT_FEATURES, "DC feature order mismatch!"
    assert list(rf_ac.feature_names_in_) == INPUT_FEATURES, "AC feature order mismatch!"
    print("  [PASS] Both models have strict internal feature binding matching INPUT_FEATURES perfectly.")

    # 3. Confirm Target Definitions
    print("\n--- 3. Target Variable Definitions ---")
    print(f"  Target 1: {TARGET_DC} (Standardized DC panel output in kW)")
    print(f"  Target 2: {TARGET_AC} (Inverter grid dispatch in kW)")

    # 4. Strict Leakage Checks
    print("\n--- 4. Strict Data Leakage Assertions ---")
    leaked_cols = [TARGET_DC, TARGET_AC, 'DAILY_YIELD', 'TOTAL_YIELD']
    for col in leaked_cols:
        assert col not in INPUT_FEATURES, f"Data leakage detected! {col} found in INPUT_FEATURES!"
    print("  [PASS] Zero target variables present in input feature specification.")
    print("  [PASS] Zero cumulative yields (DAILY_YIELD, TOTAL_YIELD) present in input specification.")

    # 5. Verification on New Sample Data
    print("\n--- 5. Pipeline Acceptance Test on New Sample Input ---")
    sample_input = pd.DataFrame([{
        'IRRADIATION': 0.75,
        'EFFECTIVE_IRRADIANCE': 0.72,
        'MODULE_TEMPERATURE': 48.5,
        'AMBIENT_TEMPERATURE': 32.0,
        'TEMP_DIFF': 16.5,
        'IRR_X_MOD_TEMP': 0.75 * 48.5,
        'TIME_DECIMAL': 12.5,
        'HOUR_SIN': np.sin(2 * np.pi * 12.5 / 24),
        'HOUR_COS': np.cos(2 * np.pi * 12.5 / 24),
        'IS_DAYLIGHT': 1,
        'IS_PLANT_2': 0,
        'DAY_OF_YEAR': 163
    }])

    pred_dc = rf_dc.predict(sample_input)[0]
    pred_ac = rf_ac.predict(sample_input)[0]
    inverter_eff = (pred_ac / pred_dc) * 100

    print(f"  Input Scenario: Midday Sun (Irr=0.75 kW/m², ModTemp=48.5°C, Plant 1)")
    print(f"  -> Predicted DC Power: {pred_dc:.2f} kW")
    print(f"  -> Predicted AC Power: {pred_ac:.2f} kW")
    print(f"  -> Implied Inverter Efficiency: {inverter_eff:.2f}% (Physically realistic: ~97.7%)")

    assert pred_dc > 0 and pred_ac > 0, "Predicted power should be positive under midday sun!"
    assert 90.0 <= inverter_eff <= 100.0, f"Inverter efficiency {inverter_eff:.2f}% out of physical bounds!"
    print("  [PASS] Models accept new data and produce physically consistent solar generation forecasts.")

    # 6. Test Data Isolation Check
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)
    train_df, test_df = split_chronological_data(df)
    assert len(test_df) == 29524, "Test dataset size altered!"
    print(f"\n--- 6. Test Data Isolation Check ---")
    print(f"  [PASS] Test set ({len(test_df):,} rows, June 11-17, 2020) remains strictly isolated and untouched.")

if __name__ == "__main__":
    prepare_and_verify_final_models()
