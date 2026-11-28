"""
Inspect Master Dataset for Phase 6 Feature Engineering
Loads data/processed/merged_solar_generation.csv and checks schema, missing values, duplicates, and variable types.
"""

from pathlib import Path
import pandas as pd

def inspect_master_dataset():
    data_path = Path("data/processed/merged_solar_generation.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"Master dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    
    print("=" * 60)
    print("TASK 1: MASTER DATASET INSPECTION")
    print("=" * 60)
    print(f"Dataset Dimensions: {df.shape[0]:,} rows x {df.shape[1]} columns")
    
    print("\n--- Column Names and Data Types ---")
    for col, dtype in df.dtypes.items():
        print(f"  - {col:<22} : {dtype}")
        
    print("\n--- First 5 Records ---")
    print(df.head(5).to_string())
    
    print("\n--- Missing Values Audit ---")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  Zero missing values detected across all columns. (Clean)")
    else:
        for col, count in missing[missing > 0].items():
            print(f"  {col}: {count} missing ({count/len(df)*100:.2f}%)")
            
    print("\n--- Duplicate Records Audit ---")
    dup_all = df.duplicated().sum()
    dup_keys = df.duplicated(subset=['DATE_TIME', 'SOURCE_KEY', 'PLANT_ID']).sum()
    print(f"  Exact duplicate rows across all columns: {dup_all}")
    print(f"  Duplicate (DATE_TIME, SOURCE_KEY, PLANT_ID) composite keys: {dup_keys}")
    
    print("\n--- Variable Type Classification ---")
    # Datetime candidate
    datetime_col = "DATE_TIME"
    # Categorical
    cat_cols = [c for c in df.select_dtypes(include=['object', 'string']).columns if c != datetime_col]
    # Numerical
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    print(f"  Datetime Variable    : ['{datetime_col}']")
    print(f"  Categorical Variables: {cat_cols}")
    print(f"  Numerical Variables  : {num_cols}")
    
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
    print(f"\n--- Temporal Span ---")
    print(f"  Earliest Timestamp : {df['DATE_TIME'].min()}")
    print(f"  Latest Timestamp   : {df['DATE_TIME'].max()}")
    print(f"  Total Duration     : {(df['DATE_TIME'].max() - df['DATE_TIME'].min()).days + 1} calendar days")

    print("\n--- Plant-wise Record Counts ---")
    for plant_id, count in df['PLANT_ID'].value_counts().items():
        inverters = df[df['PLANT_ID'] == plant_id]['SOURCE_KEY'].nunique()
        print(f"  Plant {plant_id}: {count:,} records across {inverters} inverters")

    return df

if __name__ == "__main__":
    inspect_master_dataset()
