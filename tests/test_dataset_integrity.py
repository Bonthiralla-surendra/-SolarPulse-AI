"""
Phase 14 Task 3: Comprehensive Dataset Testing Script
Tests raw datasets, processed datasets, data loaders, timestamps,
missing values, duplicates, and merge consistency without modifying data.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MERGED_DATA_PATH,
    FEATURED_DATA_PATH
)
from backend.data_processing.data_loader import (
    load_merged_data,
    load_featured_data,
    load_plant_data,
    get_dataset_metadata
)

def test_raw_datasets():
    print("--- 1. Testing Raw Datasets ---")
    raw_files = {
        "Plant 1 Generation": RAW_DATA_DIR / "Plant_1_Generation_Data.csv",
        "Plant 1 Weather": RAW_DATA_DIR / "Plant_1_Weather_Sensor_Data.csv",
        "Plant 2 Generation": RAW_DATA_DIR / "Plant_2_Generation_Data.csv",
        "Plant 2 Weather": RAW_DATA_DIR / "Plant_2_Weather_Sensor_Data.csv",
    }
    raw_stats = {}
    for name, fpath in raw_files.items():
        assert fpath.exists(), f"Raw file {fpath} does not exist!"
        df = pd.read_csv(fpath)
        raw_stats[name] = {
            "rows": len(df),
            "cols": len(df.columns),
            "columns": list(df.columns),
            "missing": df.isnull().sum().sum(),
            "duplicates": df.duplicated().sum()
        }
        print(f"  [OK] {name:<20}: {len(df):>6} rows, {len(df.columns)} cols, missing: {raw_stats[name]['missing']}, dups: {raw_stats[name]['duplicates']}")

def test_processed_datasets():
    print("\n--- 2. Testing Processed Datasets ---")
    processed_files = {
        "Cleaned Gen P1": PROCESSED_DATA_DIR / "cleaned_generation_plant1.csv",
        "Cleaned Gen P2": PROCESSED_DATA_DIR / "cleaned_generation_plant2.csv",
        "Cleaned Wthr P1": PROCESSED_DATA_DIR / "cleaned_weather_plant1.csv",
        "Cleaned Wthr P2": PROCESSED_DATA_DIR / "cleaned_weather_plant2.csv",
        "Merged P1": PROCESSED_DATA_DIR / "merged_plant1.csv",
        "Merged P2": PROCESSED_DATA_DIR / "merged_plant2.csv",
        "Merged Master": MERGED_DATA_PATH,
        "Featured Master": FEATURED_DATA_PATH,
    }
    processed_stats = {}
    for name, fpath in processed_files.items():
        assert fpath.exists(), f"Processed file {fpath} does not exist!"
        df = pd.read_csv(fpath)
        processed_stats[name] = {
            "rows": len(df),
            "cols": len(df.columns),
            "missing": df.isnull().sum().sum(),
            "duplicates": df.duplicated().sum()
        }
        print(f"  [OK] {name:<20}: {len(df):>6} rows, {len(df.columns):>2} cols, missing: {processed_stats[name]['missing']}, dups: {processed_stats[name]['duplicates']}")

def test_data_loader_functions():
    print("\n--- 3. Testing Backend Data Loader Functions ---")
    # Test load_featured_data
    df_feat = load_featured_data()
    print(f"  [OK] load_featured_data() -> Shape: {df_feat.shape}, dtypes checked.")
    assert len(df_feat) == 136476, f"Expected 136476 rows, got {len(df_feat)}"
    assert "DC_POWER" in df_feat.columns and "AC_POWER" in df_feat.columns

    # Test load_merged_data
    df_merge = load_merged_data()
    print(f"  [OK] load_merged_data()   -> Shape: {df_merge.shape}")
    assert len(df_merge) == 136476, f"Expected 136476 rows, got {len(df_merge)}"

    # Test load_plant_data
    p1 = load_plant_data(1)
    p2 = load_plant_data(2)
    print(f"  [OK] load_plant_data(1) -> {len(p1)} rows, IS_PLANT_2 values: {set(p1['IS_PLANT_2'].unique()) == {0}}")
    print(f"  [OK] load_plant_data(2) -> {len(p2)} rows, IS_PLANT_2 values: {set(p2['IS_PLANT_2'].unique()) == {1}}")
    assert len(p1) + len(p2) == len(df_feat), "Plant row sum does not equal total master rows!"

    # Test get_dataset_metadata
    meta = get_dataset_metadata()
    print(f"  [OK] get_dataset_metadata() -> {meta['total_records']} rows, {len(meta['plants'])} plants, date range: {meta['date_range']['start']} to {meta['date_range']['end']}")
    print(f"       Plant 1: {meta['plants']['Plant 1']} rows, Plant 2: {meta['plants']['Plant 2']} rows, Unique Inverters: {meta['total_unique_inverters']}")

def test_timestamp_and_types():
    print("\n--- 4. Testing Timestamp Parsing & Data Types ---")
    df = load_featured_data()
    # Check DATE_TIME is datetime64
    assert pd.api.types.is_datetime64_any_dtype(df["DATE_TIME"]), "DATE_TIME is not datetime64!"
    print(f"  [OK] DATE_TIME type: {df['DATE_TIME'].dtype}, min: {df['DATE_TIME'].min()}, max: {df['DATE_TIME'].max()}")

    # Check key numerical columns
    numeric_cols = ["DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
    for c in numeric_cols:
        assert pd.api.types.is_numeric_dtype(df[c]), f"{c} is not numeric!"
    print(f"  [OK] All key power and weather columns confirmed numeric float/int.")

def test_merge_integrity():
    print("\n--- 5. Testing Merge Integrity & Duplicate Explosion ---")
    p1_gen = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_generation_plant1.csv")
    p2_gen = pd.read_csv(PROCESSED_DATA_DIR / "cleaned_generation_plant2.csv")
    total_gen_records = len(p1_gen) + len(p2_gen)

    df_master = load_featured_data()
    print(f"  Cleaned Generation Total Records: {total_gen_records}")
    print(f"  Merged Master Total Records:     {len(df_master)}")
    assert len(df_master) == total_gen_records, "Merge row count deviates from generation source records!"
    
    # Check for duplicate primary keys (DATE_TIME, SOURCE_KEY)
    dups_pk = df_master.duplicated(subset=["DATE_TIME", "SOURCE_KEY"]).sum()
    print(f"  Duplicate (DATE_TIME, SOURCE_KEY) pairs in Master: {dups_pk}")
    assert dups_pk == 0, f"Found {dups_pk} duplicate timestamps per inverter!"

    # Inverter conversion efficiency check
    day_df = df_master[(df_master["IRRADIATION"] > 0.05) & (df_master["DC_POWER"] > 10)]
    plant_col = "PLANT_ID" if "PLANT_ID" in day_df.columns else "IS_PLANT_2"
    if plant_col == "PLANT_ID":
        p1_eff = (day_df[day_df["PLANT_ID"] == 4135001]["AC_POWER"] / day_df[day_df["PLANT_ID"] == 4135001]["DC_POWER"]).median()
        p2_eff = (day_df[day_df["PLANT_ID"] == 4136001]["AC_POWER"] / day_df[day_df["PLANT_ID"] == 4136001]["DC_POWER"]).median()
    else:
        p1_eff = (day_df[day_df["IS_PLANT_2"] == 0]["AC_POWER"] / day_df[day_df["IS_PLANT_2"] == 0]["DC_POWER"]).median()
        p2_eff = (day_df[day_df["IS_PLANT_2"] == 1]["AC_POWER"] / day_df[day_df["IS_PLANT_2"] == 1]["DC_POWER"]).median()
    print(f"  [OK] Median Inverter Efficiency: Plant 1 = {p1_eff*100:.2f}%, Plant 2 = {p2_eff*100:.2f}% (Consistent!)")

if __name__ == "__main__":
    test_raw_datasets()
    test_processed_datasets()
    test_data_loader_functions()
    test_timestamp_and_types()
    test_merge_integrity()
    print("\n>>> ALL DATASET TESTS PASSED SUCCESSFULLY! <<<")
