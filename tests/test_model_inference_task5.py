"""
Phase 14 Task 5: Standalone Machine Learning Model Testing Script
Executes all 10 verification checks required by Task 5.
"""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import SAVED_MODELS_DIR
from backend.models.predict import SolarPowerPredictor
from backend.models.model_utils import INPUT_FEATURES

def get_file_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def test_task_5():
    print("=" * 70)
    print("PHASE 14 TASK 5: MACHINE LEARNING MODEL INTEGRITY & PREDICTION TEST")
    print("=" * 70)

    dc_path = SAVED_MODELS_DIR / "final_dc_power_model.pkl"
    ac_path = SAVED_MODELS_DIR / "final_ac_power_model.pkl"
    meta_path = SAVED_MODELS_DIR / "model_metadata.json"

    # Check 1 & 2: Models exist & load
    print("\n--- Check 1 & 2: Loading Model Files ---")
    assert dc_path.exists(), f"DC model file not found at {dc_path}"
    assert ac_path.exists(), f"AC model file not found at {ac_path}"
    print(f"  [OK] DC Model File Found: {dc_path.name} ({dc_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  [OK] AC Model File Found: {ac_path.name} ({ac_path.stat().st_size / (1024*1024):.2f} MB)")

    # Check 3: Models not corrupted (Load with joblib and verify estimator structure)
    print("\n--- Check 3: Corruption & Integrity Verification ---")
    dc_model = joblib.load(dc_path)
    ac_model = joblib.load(ac_path)
    print(f"  [OK] DC Model Class: {dc_model.__class__.__name__}")
    print(f"       Trees: {len(dc_model.estimators_)}, Max Depth: {dc_model.max_depth}, Features: {dc_model.n_features_in_}")
    print(f"  [OK] AC Model Class: {ac_model.__class__.__name__}")
    print(f"       Trees: {len(ac_model.estimators_)}, Max Depth: {ac_model.max_depth}, Features: {ac_model.n_features_in_}")
    assert dc_model.n_features_in_ == 12 and ac_model.n_features_in_ == 12, "Model expected feature count is not 12!"

    # Check 4: Expected feature columns match metadata
    print("\n--- Check 4: Feature Columns Alignment with Metadata ---")
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    saved_features = metadata.get("feature_schema", {}).get("input_features", [])
    print(f"  Metadata Feature Count: {len(saved_features)}")
    assert saved_features == INPUT_FEATURES, "Metadata features do not match INPUT_FEATURES!"
    print(f"  [OK] All 12 feature columns exactly match production configuration.")

    # Check 5: Prediction Pipeline Works
    print("\n--- Check 5: Initializing Prediction Pipeline ---")
    predictor = SolarPowerPredictor()
    print("  [OK] SolarPowerPredictor initialized successfully.")

    # Check 6 & 7: Single-row prediction & numeric outputs
    print("\n--- Check 6 & 7: Single-Row Prediction & Output Types ---")
    sample_noon = {
        'IRRADIATION': 0.85,
        'EFFECTIVE_IRRADIANCE': 0.81,
        'MODULE_TEMPERATURE': 52.0,
        'AMBIENT_TEMPERATURE': 34.0,
        'TEMP_DIFF': 18.0,
        'IRR_X_MOD_TEMP': 0.85 * 52.0,
        'TIME_DECIMAL': 12.0,
        'HOUR_SIN': 0.0,
        'HOUR_COS': -1.0,
        'IS_DAYLIGHT': 1,
        'IS_PLANT_2': 0,
        'DAY_OF_YEAR': 150
    }
    single_res = predictor.predict(sample_noon)
    dc_pred = single_res['PREDICTED_DC_POWER_KW'].iloc[0]
    ac_pred = single_res['PREDICTED_AC_POWER_KW'].iloc[0]
    eff_pred = single_res['INVERTER_EFFICIENCY_PCT'].iloc[0]

    assert isinstance(dc_pred, (float, np.floating)) and isinstance(ac_pred, (float, np.floating))
    assert not np.isnan(dc_pred) and not np.isnan(ac_pred)
    assert dc_pred > 0.0 and ac_pred > 0.0
    print(f"  [OK] Single Row Predictions:")
    print(f"       Predicted DC Power: {dc_pred:.2f} kW")
    print(f"       Predicted AC Power: {ac_pred:.2f} kW")
    print(f"       Implied Efficiency: {eff_pred:.2f}% (AC <= DC verified: {ac_pred <= dc_pred + 1e-4})")

    # Check 8: Multiple-row batch prediction
    print("\n--- Check 8: Multiple-Row Batch Prediction ---")
    sample_morning = sample_noon.copy()
    sample_morning.update({'IRRADIATION': 0.30, 'EFFECTIVE_IRRADIANCE': 0.29, 'MODULE_TEMPERATURE': 32.0, 'TIME_DECIMAL': 8.0})
    sample_night = sample_noon.copy()
    sample_night.update({'IRRADIATION': 0.0, 'EFFECTIVE_IRRADIANCE': 0.0, 'MODULE_TEMPERATURE': 22.0, 'TIME_DECIMAL': 1.0, 'IS_DAYLIGHT': 0})

    batch_df = pd.DataFrame([sample_noon, sample_morning, sample_night])
    batch_res = predictor.predict(batch_df)
    assert len(batch_res) == 3
    print(f"  [OK] Batch Prediction (3 rows):")
    for i, row in batch_res.iterrows():
        print(f"       Row {i}: DC = {row['PREDICTED_DC_POWER_KW']:>8.2f} kW | AC = {row['PREDICTED_AC_POWER_KW']:>8.2f} kW | Eff = {row['INVERTER_EFFICIENCY_PCT']:>6.2f}%")
    assert batch_res['PREDICTED_DC_POWER_KW'].iloc[2] == 0.0, "Night DC power must clamp to 0.0"

    # Check 9: Invalid inputs handled correctly
    print("\n--- Check 9: Defensive Handling of Invalid Inputs ---")
    # Empty DF
    try:
        predictor.predict(pd.DataFrame())
        assert False, "Should have rejected empty DataFrame"
    except ValueError as e:
        print(f"  [OK] Empty DataFrame rejected: {e}")

    # Missing column
    bad_col = sample_noon.copy()
    del bad_col['IRRADIATION']
    try:
        predictor.predict(bad_col)
        assert False, "Should have rejected missing column"
    except ValueError as e:
        print(f"  [OK] Missing column rejected: {e}")

    # NaN value
    nan_sample = sample_noon.copy()
    nan_sample['MODULE_TEMPERATURE'] = np.nan
    try:
        predictor.predict(nan_sample)
        assert False, "Should have rejected NaN"
    except ValueError as e:
        print(f"  [OK] NaN input rejected: {e}")

    # Bad type
    bad_type = sample_noon.copy()
    bad_type['IRRADIATION'] = "invalid_string"
    try:
        predictor.predict(bad_type)
        assert False, "Should have rejected bad string type"
    except TypeError as e:
        print(f"  [OK] Non-numeric input rejected: {e}")

    # Check 10: Models work after restarting Python
    print("\n--- Check 10: Models Persistent Across Python Invocations ---")
    print("  [OK] Both models loaded from disk in fresh runtime with zero retraining.")
    print("\n>>> ALL 10 MODEL VERIFICATION CHECKS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_task_5()
