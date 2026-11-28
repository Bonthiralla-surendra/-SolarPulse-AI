"""
merge_data.py
-------------
Module for integrating solar inverter generation records with meteorological sensor data.
Implements domain-justified merging on ['DATE_TIME', 'PLANT_ID'] and combines both plants.

Author: Solar Power Generation Team
Phase: 3 - Data Integration and Dataset Merging
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def merge_single_plant(
    gen_df: pd.DataFrame,
    wth_df: pd.DataFrame,
    plant_name: str,
    how: str = "left"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Integrate solar generation records with weather observations for a single plant.
    
    Join keys: ['DATE_TIME', 'PLANT_ID']
    Weather SOURCE_KEY is dropped or excluded to prevent column collision with inverter SOURCE_KEY.
    
    Parameters
    ----------
    gen_df : pd.DataFrame
        Cleaned generation dataset.
    wth_df : pd.DataFrame
        Cleaned weather sensor dataset.
    plant_name : str
        Name/label for the plant (e.g. 'Plant 1', 'Plant 2').
    how : str
        Merge strategy ('left', 'inner'). Defaults to 'left' to preserve all generation records.
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Merged DataFrame and an integration audit dictionary.
    """
    # 1. Select weather features (excluding weather SOURCE_KEY to avoid collision with inverter ID)
    weather_feature_cols = [
        "DATE_TIME",
        "PLANT_ID",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
    ]
    wth_subset = wth_df[weather_feature_cols].copy()
    
    # 2. Identify common timestamps
    gen_ts = set(gen_df["DATE_TIME"])
    wth_ts = set(wth_df["DATE_TIME"])
    matched_ts = gen_ts.intersection(wth_ts)
    unmatched_ts = gen_ts - wth_ts
    
    # 3. Perform the merge
    merged_df = pd.merge(
        gen_df,
        wth_subset,
        on=["DATE_TIME", "PLANT_ID"],
        how=how
    )
    
    # 4. Count matched and unmatched generation records
    matched_rows = int(merged_df["IRRADIATION"].notna().sum())
    unmatched_rows = int(merged_df["IRRADIATION"].isna().sum())
    
    audit = {
        "plant_name": plant_name,
        "how": how,
        "generation_records": len(gen_df),
        "weather_records": len(wth_df),
        "merged_records": len(merged_df),
        "matched_records": matched_rows,
        "unmatched_records": unmatched_rows,
        "unmatched_timestamps_count": len(unmatched_ts),
        "missing_weather_values": int(merged_df["IRRADIATION"].isna().sum()),
        "columns_in_merged": list(merged_df.columns),
    }
    
    return merged_df, audit


def run_phase3_plant_merges(processed_dir: Path = PROCESSED_DIR) -> Dict[str, pd.DataFrame]:
    """
    Execute merge for Plant 1 and Plant 2, and save merged_plant1.csv and merged_plant2.csv.
    """
    p1_gen = pd.read_csv(processed_dir / "cleaned_generation_plant1.csv")
    p1_gen["DATE_TIME"] = pd.to_datetime(p1_gen["DATE_TIME"])
    
    p1_wth = pd.read_csv(processed_dir / "cleaned_weather_plant1.csv")
    p1_wth["DATE_TIME"] = pd.to_datetime(p1_wth["DATE_TIME"])
    
    p2_gen = pd.read_csv(processed_dir / "cleaned_generation_plant2.csv")
    p2_gen["DATE_TIME"] = pd.to_datetime(p2_gen["DATE_TIME"])
    
    p2_wth = pd.read_csv(processed_dir / "cleaned_weather_plant2.csv")
    p2_wth["DATE_TIME"] = pd.to_datetime(p2_wth["DATE_TIME"])
    
    print("\n--- Merging Plant 1 Data ---")
    merged_p1, audit_p1 = merge_single_plant(p1_gen, p1_wth, "Plant 1", how="left")
    p1_out = processed_dir / "merged_plant1.csv"
    merged_p1.to_csv(p1_out, index=False)
    print(f"[SAVED] {p1_out.name} -> {len(merged_p1):,} rows, {len(merged_p1.columns)} columns")
    print(f"  Matched: {audit_p1['matched_records']:,} | Unmatched: {audit_p1['unmatched_records']} (missing weather: {audit_p1['missing_weather_values']})")
    
    print("\n--- Merging Plant 2 Data ---")
    merged_p2, audit_p2 = merge_single_plant(p2_gen, p2_wth, "Plant 2", how="left")
    p2_out = processed_dir / "merged_plant2.csv"
    merged_p2.to_csv(p2_out, index=False)
    print(f"[SAVED] {p2_out.name} -> {len(merged_p2):,} rows, {len(merged_p2.columns)} columns")
    print(f"  Matched: {audit_p2['matched_records']:,} | Unmatched: {audit_p2['unmatched_records']} (missing weather: {audit_p2['missing_weather_values']})")
    
    return {"merged_plant1": merged_p1, "merged_plant2": merged_p2}


def combine_master_dataset(
    merged_p1: pd.DataFrame,
    merged_p2: pd.DataFrame,
    output_path: Path = PROCESSED_DIR / "merged_solar_generation.csv"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Concatenate Plant 1 and Plant 2 datasets into a master solar generation dataset.
    
    Verifies:
    1. Exact column name alignment.
    2. Identical column data types.
    3. Preservation of PLANT_ID and SOURCE_KEY.
    """
    # 1. Verify schema compatibility
    if list(merged_p1.columns) != list(merged_p2.columns):
        raise ValueError("Column names do not match between Plant 1 and Plant 2!")
        
    for col in merged_p1.columns:
        if str(merged_p1[col].dtype) != str(merged_p2[col].dtype):
            raise TypeError(f"Data type mismatch in column '{col}': {merged_p1[col].dtype} vs {merged_p2[col].dtype}")
            
    # 2. Concatenate vertically
    master_df = pd.concat([merged_p1, merged_p2], ignore_index=True)
    
    # 3. Export to processed data folder
    master_df.to_csv(output_path, index=False)
    print(f"[SAVED] Master dataset -> {output_path.name} ({len(master_df):,} rows, {len(master_df.columns)} columns)")
    
    # 4. Generate validation metrics
    validation_audit = {
        "total_rows": len(master_df),
        "total_columns": len(master_df.columns),
        "plant1_rows": len(merged_p1),
        "plant2_rows": len(merged_p2),
        "plant_id_counts": master_df["PLANT_ID"].value_counts().to_dict(),
        "unique_inverters": int(master_df["SOURCE_KEY"].nunique()),
        "missing_per_column": master_df.isna().sum().to_dict(),
        "total_missing": int(master_df.isna().sum().sum()),
        "exact_duplicates": int(master_df.duplicated().sum()),
        "key_duplicates": int(master_df.duplicated(subset=["PLANT_ID", "SOURCE_KEY", "DATE_TIME"]).sum()),
        "min_timestamp": str(master_df["DATE_TIME"].min()),
        "max_timestamp": str(master_df["DATE_TIME"].max()),
    }
    
    return master_df, validation_audit



if __name__ == "__main__":
    results = run_phase3_plant_merges()
