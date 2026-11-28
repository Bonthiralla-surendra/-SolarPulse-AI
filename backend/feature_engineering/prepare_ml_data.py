"""
Prepare and Export ML-Ready Datasets Module
Executes the complete feature engineering pipeline and exports clean, validated CSV files.
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.feature_engineering.time_features import extract_time_features
from backend.feature_engineering.weather_features import extract_weather_features
from backend.feature_engineering.generation_features import standardize_generation_units
from backend.feature_engineering.categorical_encoding import encode_categorical_features
from backend.feature_engineering.feature_selection import (
    DC_POWER_INPUT_FEATURES,
    AC_POWER_WEATHER_FEATURES
)

def build_featured_dataset(raw_csv_path: Path) -> pd.DataFrame:
    """
    Applies the full sequential feature engineering pipeline:
      1. Time feature extraction & cyclical encoding
      2. Weather imputation, thermodynamic gradients & interactions
      3. Generation unit standardization & inverter efficiency
      4. Categorical binary, ordinal, and one-hot encoding
    """
    print(f"Loading raw merged dataset from: {raw_csv_path}")
    df = pd.read_csv(raw_csv_path)
    
    print("1. Extracting calendar, diurnal, and cyclical time features...")
    df = extract_time_features(df)
    
    print("2. Imputing weather sensors and extracting thermodynamic features...")
    df = extract_weather_features(df)
    
    print("3. Standardizing generation units and calculating inverter efficiencies...")
    df = standardize_generation_units(df)
    
    print("4. Encoding categorical tiers and dummy variables...")
    df = encode_categorical_features(df)
    
    return df

def export_ml_datasets():
    data_dir = PROJECT_ROOT / "data" / "processed"
    raw_path = data_dir / "merged_solar_generation.csv"
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Source file not found at: {raw_path}")
        
    df_featured = build_featured_dataset(raw_path)
    
    # 1. Master featured dataset
    featured_csv = data_dir / "featured_solar_generation.csv"
    print(f"\nExporting Master Featured Dataset to: {featured_csv}")
    df_featured.to_csv(featured_csv, index=False)
    print(f"  Saved {len(df_featured):,} rows x {df_featured.shape[1]} columns ({featured_csv.stat().st_size / (1024*1024):.2f} MB)")
    
    # 2. Target 1 Dataset: DC_POWER_KW
    dc_cols = ['DATE_TIME', 'PLANT_ID', 'SOURCE_KEY'] + DC_POWER_INPUT_FEATURES + ['DC_POWER_KW']
    df_dc = df_featured[dc_cols].copy()
    dc_csv = data_dir / "dc_power_features.csv"
    print(f"\nExporting DC Power ML Dataset to: {dc_csv}")
    df_dc.to_csv(dc_csv, index=False)
    print(f"  Saved {len(df_dc):,} rows x {df_dc.shape[1]} columns ({dc_csv.stat().st_size / (1024*1024):.2f} MB)")
    
    # 3. Target 2 Dataset: AC_POWER (Weather-to-Grid)
    ac_cols = ['DATE_TIME', 'PLANT_ID', 'SOURCE_KEY'] + AC_POWER_WEATHER_FEATURES + ['AC_POWER']
    df_ac = df_featured[ac_cols].copy()
    ac_csv = data_dir / "ac_power_features.csv"
    print(f"\nExporting AC Power ML Dataset to: {ac_csv}")
    df_ac.to_csv(ac_csv, index=False)
    print(f"  Saved {len(df_ac):,} rows x {df_ac.shape[1]} columns ({ac_csv.stat().st_size / (1024*1024):.2f} MB)")
    
    # 4. Integrity Verification
    print("\n" + "=" * 70)
    print("TASK 11: EXPORT VERIFICATION AND INTEGRITY AUDIT")
    print("=" * 70)
    for name, p, cols_count in [
        ("Master Featured", featured_csv, df_featured.shape[1]),
        ("DC Power Features", dc_csv, df_dc.shape[1]),
        ("AC Power Features", ac_csv, df_ac.shape[1])
    ]:
        print(f"Dataset: {name:<20} | Path: {p.name:<32} | Rows: {len(df_featured):,} | Columns: {cols_count} | Nulls: {pd.read_csv(p, nrows=1000).isnull().sum().sum()}")
        
    return df_featured

if __name__ == "__main__":
    export_ml_datasets()
