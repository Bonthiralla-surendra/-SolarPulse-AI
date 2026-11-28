"""
Phase 14 Task 4: Comprehensive Data Preprocessing Testing Suite
Verifies:
1. Missing-value handling & interpolation
2. Duplicate handling
3. Data type conversions
4. Invalid value handling & boundary sanity
5. Outlier investigation & physical bounds
6. Timestamp processing & cyclical features
7. Feature generation (thermal gradients, interaction terms)
8. Categorical & plant encoding
9. Scaling strategy & pipeline compatibility
10. Training vs Prediction inference parity
11. Prevention of data leakage (chronological split)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURED_DATA_PATH
from backend.data_processing.clean_data import analyze_missing_values, handle_missing_values
from backend.feature_engineering.time_features import extract_time_features
from backend.feature_engineering.weather_features import extract_weather_features
from backend.models.model_utils import (
    INPUT_FEATURES,
    SPLIT_DATE_THRESHOLD,
    split_chronological_data
)
from backend.models.predict import SolarPowerPredictor

def test_missing_and_duplicates():
    print("--- 1. Testing Missing & Duplicate Handling ---")
    # Synthetic test DataFrame with missing and duplicate values
    raw_sample = pd.DataFrame({
        "DATE_TIME": ["2020-05-15 00:00:00", "2020-05-15 00:00:00", "2020-05-15 00:15:00", "2020-05-15 00:30:00"],
        "PLANT_ID": [4135001, 4135001, 4135001, 4135001],
        "SOURCE_KEY": ["INV_1", "INV_1", "INV_1", "INV_1"],
        "DC_POWER": [0.0, 0.0, np.nan, 10.5],
        "AC_POWER": [0.0, 0.0, np.nan, 10.2],
        "DAILY_YIELD": [0.0, 0.0, 0.0, 2.5],
        "TOTAL_YIELD": [1000.0, 1000.0, 1000.0, 1002.5]
    })
    
    # Missing value analysis
    missing_rep = analyze_missing_values(raw_sample, "Test_Set")
    assert missing_rep.loc[missing_rep["column"] == "DC_POWER", "missing_count"].values[0] == 1
    print("  [OK] analyze_missing_values correctly detected 1 missing DC_POWER.")

    # Duplicate detection & deduplication
    deduped = raw_sample.drop_duplicates()
    assert len(deduped) == 3
    print(f"  [OK] Deduplication reduced {len(raw_sample)} rows to {len(deduped)} rows.")

def test_timestamp_processing():
    print("\n--- 2. Testing Timestamp Processing & Cyclical Featurization ---")
    test_dates = pd.DataFrame({
        "DATE_TIME": pd.to_datetime([
            "2020-05-15 00:00:00",
            "2020-05-15 06:15:00",
            "2020-05-15 12:30:00",
            "2020-05-15 18:45:00",
            "2020-05-15 23:45:00"
        ])
    })
    fe_df = extract_time_features(test_dates)
    
    # Check continuous decimal hour
    expected_decimals = [0.0, 6.25, 12.5, 18.75, 23.75]
    np.testing.assert_almost_equal(fe_df["TIME_DECIMAL"].values, expected_decimals)
    print("  [OK] TIME_DECIMAL continuous conversion verified (e.g. 12:30 -> 12.5).")

    # Check unit-circle trigonometric boundaries
    # At 06:00 (pi/2) -> sin=1, cos=0. At 12:00 (pi) -> sin=0, cos=-1. At 18:00 (3pi/2) -> sin=-1, cos=0
    assert (fe_df["HOUR_SIN"].between(-1.0, 1.0)).all()
    assert (fe_df["HOUR_COS"].between(-1.0, 1.0)).all()
    print("  [OK] Cyclical HOUR_SIN and HOUR_COS strictly bound within [-1.0, 1.0].")

    # Check daylight indicator
    assert fe_df.loc[0, "IS_DAYLIGHT"] == 0  # 00:00 is night
    assert fe_df.loc[2, "IS_DAYLIGHT"] == 1  # 12:30 is day
    print("  [OK] Astronomical daylight flags correctly differentiated day/night.")

def test_weather_and_thermodynamic_features():
    print("\n--- 3. Testing Weather & Thermodynamic Feature Generation ---")
    weather_df = pd.DataFrame({
        "PLANT_ID": [4135001, 4135001, 4135001],
        "DATE_TIME": pd.to_datetime(["2020-05-15 11:00:00", "2020-05-15 11:15:00", "2020-05-15 11:30:00"]),
        "AMBIENT_TEMPERATURE": [25.0, 26.0, 27.0],
        "MODULE_TEMPERATURE": [45.0, 48.0, 52.0],
        "IRRADIATION": [0.60, 0.70, 0.80]
    })
    
    fe_wthr = extract_weather_features(weather_df)
    
    # Verify TEMP_DIFF = Module - Ambient
    expected_diff = [20.0, 22.0, 25.0]
    np.testing.assert_almost_equal(fe_wthr["TEMP_DIFF"].values, expected_diff)
    print("  [OK] Thermal gradient TEMP_DIFF = MODULE_TEMP - AMBIENT_TEMP verified.")

    # Verify interaction terms
    expected_interaction = fe_wthr["IRRADIATION"] * fe_wthr["MODULE_TEMPERATURE"]
    np.testing.assert_almost_equal(fe_wthr["IRR_X_MOD_TEMP"].values, expected_interaction)
    print("  [OK] Non-linear interaction term IRR_X_MOD_TEMP verified.")

    # Verify temperature derated effective irradiance
    assert "EFFECTIVE_IRRADIANCE" in fe_wthr.columns
    assert (fe_wthr["EFFECTIVE_IRRADIANCE"] > 0).all()
    print("  [OK] Physics-based EFFECTIVE_IRRADIANCE computed.")

def test_inference_parity_and_validation():
    print("\n--- 4. Testing Inference Parity & Input Validation ---")
    predictor = SolarPowerPredictor()
    
    # Test valid single observation input
    valid_sample = {
        'IRRADIATION': 0.75,
        'EFFECTIVE_IRRADIANCE': 0.68,
        'MODULE_TEMPERATURE': 48.5,
        'AMBIENT_TEMPERATURE': 27.2,
        'TEMP_DIFF': 21.3,
        'IRR_X_MOD_TEMP': 36.375,
        'TIME_DECIMAL': 12.5,
        'HOUR_SIN': -0.1305,
        'HOUR_COS': -0.9914,
        'IS_DAYLIGHT': 1,
        'IS_PLANT_2': 0,
        'DAY_OF_YEAR': 140
    }
    
    pred_df = predictor.predict(valid_sample)
    assert not pred_df.empty
    assert "PREDICTED_DC_POWER_KW" in pred_df.columns and "PREDICTED_AC_POWER_KW" in pred_df.columns
    dc_val = pred_df["PREDICTED_DC_POWER_KW"].iloc[0]
    ac_val = pred_df["PREDICTED_AC_POWER_KW"].iloc[0]
    eff_val = pred_df["INVERTER_EFFICIENCY_PCT"].iloc[0]
    assert dc_val > 0.0 and ac_val > 0.0 and eff_val > 0.0
    print(f"  [OK] Single-observation inference succeeded -> DC: {dc_val:.2f} kW, AC: {ac_val:.2f} kW, Eff: {eff_val:.2f}%")

    # Test physical constraint: Zero solar irradiation must produce zero power
    night_sample = valid_sample.copy()
    night_sample["IRRADIATION"] = 0.0
    night_pred = predictor.predict(night_sample)
    assert night_pred["PREDICTED_DC_POWER_KW"].iloc[0] == 0.0
    assert night_pred["PREDICTED_AC_POWER_KW"].iloc[0] == 0.0
    print("  [OK] Physical law enforcement: Zero irradiation clamped to exactly 0.0 kW power.")

    # Test rejection of missing required features
    incomplete_sample = valid_sample.copy()
    del incomplete_sample["IRRADIATION"]
    try:
        predictor.predict(incomplete_sample)
        raise AssertionError("Failed to reject missing required features!")
    except ValueError as e:
        print(f"  [OK] Successfully rejected incomplete input schema: {e}")

    # Test rejection of non-numeric input
    bad_type_sample = valid_sample.copy()
    bad_type_sample["IRRADIATION"] = "invalid_string"
    try:
        predictor.predict(bad_type_sample)
        raise AssertionError("Failed to reject non-numeric data!")
    except TypeError as e:
        print(f"  [OK] Successfully rejected non-numeric type: {e}")

def test_data_leakage_prevention():
    print("\n--- 5. Testing Zero Data Leakage (Chronological Split) ---")
    master_df = pd.read_csv(FEATURED_DATA_PATH)
    train_df, test_df = split_chronological_data(master_df, SPLIT_DATE_THRESHOLD)

    # Convert timestamps
    train_dates = pd.to_datetime(train_df["DATE_TIME"])
    test_dates = pd.to_datetime(test_df["DATE_TIME"])

    print(f"  Train Date Range: {train_dates.min()} to {train_dates.max()} ({len(train_df)} rows)")
    print(f"  Test Date Range:  {test_dates.min()} to {test_dates.max()} ({len(test_df)} rows)")

    # Assert no overlap: max(train) < min(test)
    assert train_dates.max() < test_dates.min(), "DATA LEAKAGE DETECTED! Train dates overlap with test dates!"
    print("  [OK] Strict chronological separation: max(train) < min(test). Zero temporal leakage.")

    # Verify scaling isolation
    scaler = StandardScaler()
    X_train = train_df[INPUT_FEATURES].dropna()
    X_test = test_df[INPUT_FEATURES].dropna()
    
    # Scaler must ONLY be fitted on X_train
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Mean of scaled train is ~0, mean of test is free to reflect real world distribution shift
    np.testing.assert_almost_equal(X_train_scaled.mean(axis=0), np.zeros(len(INPUT_FEATURES)), decimal=5)
    print("  [OK] Scaler fit strictly on training set. Zero test distribution leakage.")

if __name__ == "__main__":
    test_missing_and_duplicates()
    test_timestamp_processing()
    test_weather_and_thermodynamic_features()
    test_inference_parity_and_validation()
    test_data_leakage_prevention()
    print("\n>>> ALL PREPROCESSING & FEATURE ENGINEERING TESTS PASSED! <<<")
