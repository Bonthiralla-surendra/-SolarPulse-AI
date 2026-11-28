"""
Task 1: Verification and Inspection of Phase 6 Engineered Dataset
Audits data/processed/featured_solar_generation.csv for Phase 7 model training.
"""

from pathlib import Path
import pandas as pd

def verify_engineered_dataset():
    data_path = Path("data/processed/featured_solar_generation.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"Featured dataset not found at {data_path}")

    df = pd.read_csv(data_path)

    print("=" * 70)
    print("TASK 1: ENGINEERED DATASET VERIFICATION FOR PHASE 7")
    print("=" * 70)
    print(f"Dataset Dimensions: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("\n--- Column Names and Data Types ---")
    for col, dtype in df.dtypes.items():
        print(f"  - {col:<26} : {dtype}")

    print("\n--- First 5 Records of Key Features ---")
    key_cols = [
        'DATE_TIME', 'PLANT_ID', 'SOURCE_KEY',
        'IRRADIATION', 'EFFECTIVE_IRRADIANCE', 'TEMP_DIFF',
        'TIME_DECIMAL', 'HOUR_SIN', 'HOUR_COS', 'IS_DAYLIGHT', 'IS_PLANT_2',
        'DC_POWER_KW', 'AC_POWER'
    ]
    print(df[key_cols].head(5).to_string())

    print("\n--- Missing Values Audit ---")
    # Check nulls in key candidate features and targets
    nulls = df[key_cols].isnull().sum()
    if nulls.sum() == 0:
        print("  Zero missing values across all key candidate predictors and targets. (Clean)")
    else:
        for col, count in nulls[nulls > 0].items():
            print(f"  {col}: {count} missing")

    print("\n--- Duplicate Records Audit ---")
    dup_all = df.duplicated().sum()
    dup_keys = df.duplicated(subset=['DATE_TIME', 'SOURCE_KEY', 'PLANT_ID']).sum()
    print(f"  Exact duplicate rows: {dup_all}")
    print(f"  Duplicate (DATE_TIME, SOURCE_KEY, PLANT_ID) keys: {dup_keys}")

    print("\n--- Target Variables Verification ---")
    print("Target 1 (DC Power):")
    print(f"  - Raw DC_POWER max          : {df['DC_POWER'].max():.2f}")
    print(f"  - Standardized DC_POWER_KW  : Min={df['DC_POWER_KW'].min():.2f}, Mean={df['DC_POWER_KW'].mean():.2f}, Max={df['DC_POWER_KW'].max():.2f} kW")
    print("Target 2 (AC Power):")
    print(f"  - AC_POWER                  : Min={df['AC_POWER'].min():.2f}, Mean={df['AC_POWER'].mean():.2f}, Max={df['AC_POWER'].max():.2f} kW")

    print("\n--- Phase 6 Feature Selection Recommendations Check ---")
    rec_features = [
        'IRRADIATION', 'EFFECTIVE_IRRADIANCE', 'MODULE_TEMPERATURE',
        'AMBIENT_TEMPERATURE', 'TEMP_DIFF', 'IRR_X_MOD_TEMP',
        'TIME_DECIMAL', 'HOUR_SIN', 'HOUR_COS', 'IS_DAYLIGHT',
        'IS_PLANT_2', 'DAY_OF_YEAR'
    ]
    missing_feats = [f for f in rec_features if f not in df.columns]
    if not missing_feats:
        print(f"  All {len(rec_features)} recommended Phase 6 predictors are present and verified in the dataset.")
    else:
        print(f"  WARNING: Missing recommended features: {missing_feats}")

    return df

if __name__ == "__main__":
    verify_engineered_dataset()
