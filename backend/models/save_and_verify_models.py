"""
Model Persistence and Verification Module
Saves trained Scikit-Learn pipelines to saved_models/ and verifies reloadability and prediction parity.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.train_dc_model import train_dc_linear_regression
from backend.models.train_ac_model import train_ac_linear_regression
from backend.models.model_utils import INPUT_FEATURES

def save_and_verify_models():
    save_dir = PROJECT_ROOT / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TASK 11: MODEL ARTIFACT SERIALIZATION AND VERIFICATION")
    print("=" * 70)

    # 1. Train both pipelines
    print("Training DC Power Pipeline...")
    dc_pipe, _, _, X_test_dc, _, dc_pred = train_dc_linear_regression()
    
    print("\nTraining AC Power Pipeline...")
    ac_pipe, _, _, X_test_ac, _, ac_pred = train_ac_linear_regression()

    # 2. Save full pipelines (StandardScaler + LinearRegression)
    dc_path = save_dir / "linear_regression_dc.pkl"
    ac_path = save_dir / "linear_regression_ac.pkl"

    print(f"\nSerializing DC pipeline to: {dc_path}")
    joblib.dump(dc_pipe, dc_path)

    print(f"Serializing AC pipeline to: {ac_path}")
    joblib.dump(ac_pipe, ac_path)

    # 3. Verify File Existence and Sizes
    print("\n--- Disk File Verification ---")
    for name, p in [("DC Model", dc_path), ("AC Model", ac_path)]:
        exists = p.exists()
        size_kb = p.stat().st_size / 1024.0 if exists else 0.0
        print(f"  {name:<10} | Path: {p.name:<26} | Exists: {exists} | Size: {size_kb:.2f} KB")

    # 4. Reload from disk using joblib.load()
    print("\nReloading models from disk for verification...")
    reloaded_dc_pipe = joblib.load(dc_path)
    reloaded_ac_pipe = joblib.load(ac_path)
    print("Models reloaded successfully.")

    # 5. Parity Test (Reloaded predictions must match original predictions identically)
    reloaded_dc_pred = np.maximum(0.0, reloaded_dc_pipe.predict(X_test_dc))
    reloaded_ac_pred = np.maximum(0.0, reloaded_ac_pipe.predict(X_test_ac))

    dc_diff = np.max(np.abs(dc_pred - reloaded_dc_pred))
    ac_diff = np.max(np.abs(ac_pred - reloaded_ac_pred))

    print("\n--- Prediction Parity Test ---")
    print(f"  Maximum Absolute Discrepancy (DC Model): {dc_diff:.10f} kW (Must be 0.0)")
    print(f"  Maximum Absolute Discrepancy (AC Model): {ac_diff:.10f} kW (Must be 0.0)")

    assert dc_diff < 1e-7, "Reloaded DC predictions do not match original!"
    assert ac_diff < 1e-7, "Reloaded AC predictions do not match original!"
    print("  [PASS] Reloaded pipelines produce 100% identical predictions to in-memory models.")

    # 6. Single-Row Sample Inference Demonstration
    sample_input = pd.DataFrame([{
        'IRRADIATION': 0.75,
        'EFFECTIVE_IRRADIANCE': 0.68,
        'MODULE_TEMPERATURE': 48.5,
        'AMBIENT_TEMPERATURE': 32.0,
        'TEMP_DIFF': 16.5,
        'IRR_X_MOD_TEMP': 0.75 * 48.5,
        'TIME_DECIMAL': 12.5,
        'HOUR_SIN': np.sin(2 * np.pi * 12.5 / 24.0),
        'HOUR_COS': np.cos(2 * np.pi * 12.5 / 24.0),
        'IS_DAYLIGHT': 1,
        'IS_PLANT_2': 0,
        'DAY_OF_YEAR': 150
    }])[INPUT_FEATURES]

    sample_dc = reloaded_dc_pipe.predict(sample_input)[0]
    sample_ac = reloaded_ac_pipe.predict(sample_input)[0]
    print("\n--- Single-Observation Live Inference Test ---")
    print(f"  Input: Irradiance = 0.75 kW/m², Module Temp = 48.5°C, Plant 1 at 12:30 PM")
    print(f"  -> Predicted DC Power Output: {sample_dc:.2f} kW")
    print(f"  -> Predicted AC Power Output: {sample_ac:.2f} kW")
    print(f"  -> Implied Inverter Efficiency: {(sample_ac / sample_dc)*100:.2f}%")

if __name__ == "__main__":
    save_and_verify_models()
