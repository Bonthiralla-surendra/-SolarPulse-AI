"""
clean_data.py
-------------
Module for data quality checks, missing value analysis, duplicate detection,
data type correction, and cleaning for solar power generation datasets.

Author: Solar Power Generation Team
Phase: 2 - Data Cleaning and Preprocessing
"""

from typing import Dict, Any, Tuple
from pathlib import Path
import pandas as pd
import numpy as np


def analyze_missing_values(df: pd.DataFrame, dataset_name: str = "Dataset") -> pd.DataFrame:
    """
    Perform a complete missing-value analysis across all columns of a DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to inspect.
    dataset_name : str
        Human-readable name of the dataset.
        
    Returns
    -------
    pd.DataFrame
        Summary table containing missing count and percentage for each column.
    """
    total_rows = len(df)
    missing_count = df.isna().sum()
    missing_pct = (df.isna().mean() * 100).round(4)
    
    summary = pd.DataFrame({
        "dataset": dataset_name,
        "column": df.columns,
        "total_rows": total_rows,
        "missing_count": missing_count.values,
        "missing_percentage": missing_pct.values,
        "dtype": df.dtypes.astype(str).values
    })
    return summary


def handle_missing_values(df: pd.DataFrame, dataset_name: str = "Dataset") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Handle missing values based on domain-appropriate imputation strategies.
    
    In solar sensor datasets:
    - If no missing values exist, verify integrity.
    - If time-series sensors have small missing gaps, forward/backward fill or linear
      interpolation within the same inverter/sensor is preferred over mean imputation.
    - If an identifier is missing, investigate or isolate rather than guessing.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dataset_name : str
        Human-readable name of the dataset.
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Cleaned copy of DataFrame and audit metadata dictionary.
    """
    df_clean = df.copy()
    total_missing_before = int(df_clean.isna().sum().sum())
    
    audit = {
        "dataset_name": dataset_name,
        "missing_before": total_missing_before,
        "strategy_applied": "None needed (0 missing values confirmed)" if total_missing_before == 0 else "Interpolation/Imputation",
        "missing_after": 0
    }
    
    if total_missing_before == 0:
        audit["missing_after"] = 0
        return df_clean, audit
    
    # If missing values ever exist in future runs:
    # 1. Forward-fill / linear interpolate continuous sensor measurements
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_clean[col].isna().sum() > 0:
            df_clean[col] = df_clean[col].interpolate(method="linear").bfill()
            
    audit["missing_after"] = int(df_clean.isna().sum().sum())
    return df_clean, audit


def analyze_duplicates(df: pd.DataFrame, dataset_name: str = "Dataset", is_generation: bool = True) -> Dict[str, Any]:
    """
    Perform an in-depth duplicate analysis:
    1. Exact full-row duplicates.
    2. Primary/composite key duplicates:
       - For generation: (DATE_TIME, SOURCE_KEY)
       - For weather: (DATE_TIME)
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dataset_name : str
        Human-readable name of the dataset.
    is_generation : bool
        True if generation data, False if weather data.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with duplicate metrics.
    """
    total_rows = len(df)
    exact_duplicates = int(df.duplicated().sum())
    unique_timestamps = int(df["DATE_TIME"].nunique())
    
    if is_generation:
        composite_subset = ["DATE_TIME", "SOURCE_KEY"]
        composite_duplicates = int(df.duplicated(subset=composite_subset).sum())
        unique_entities = int(df["SOURCE_KEY"].nunique())
        entity_name = "inverters"
    else:
        composite_subset = ["DATE_TIME"]
        composite_duplicates = int(df.duplicated(subset=composite_subset).sum())
        unique_entities = int(df["SOURCE_KEY"].nunique())
        entity_name = "weather_sensors"
        
    return {
        "dataset_name": dataset_name,
        "total_rows": total_rows,
        "exact_duplicates": exact_duplicates,
        "unique_timestamps": unique_timestamps,
        "unique_entities": unique_entities,
        "entity_type": entity_name,
        "composite_key": composite_subset,
        "composite_duplicates": composite_duplicates,
        "action_taken": "No removal needed (0 duplicates confirmed)" if exact_duplicates == 0 and composite_duplicates == 0 else "Removed duplicates"
    }


def handle_duplicates(df: pd.DataFrame, dataset_name: str = "Dataset", is_generation: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Safely remove confirmed unwanted duplicates while preserving valid time-series observations.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dataset_name : str
        Human-readable name of the dataset.
    is_generation : bool
        True if generation data, False if weather data.
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Cleaned DataFrame and audit report.
    """
    df_clean = df.copy()
    rows_before = len(df_clean)
    
    # 1. Remove exact duplicate rows if any
    df_clean = df_clean.drop_duplicates()
    
    # 2. Check composite key duplicates
    key = ["DATE_TIME", "SOURCE_KEY"] if is_generation else ["DATE_TIME"]
    df_clean = df_clean.drop_duplicates(subset=key, keep="first")
    
    rows_after = len(df_clean)
    rows_removed = rows_before - rows_after
    
    audit = {
        "dataset_name": dataset_name,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_removed,
        "dedup_key": key
    }
    return df_clean, audit


def correct_datatypes_and_timestamps(
    df: pd.DataFrame, dataset_name: str = "Dataset", is_generation: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Standardize timestamp formats and enforce strict numerical types.
    
    1. Parse DATE_TIME into pandas datetime64[ns].
       - plant_1_generation uses format: '%d-%m-%Y %H:%M'
       - plant_1_weather and plant_2 datasets use format: '%Y-%m-%d %H:%M:%S'
    2. Convert numerical measurement columns to float64 with errors='coerce'.
    3. Ensure identifier columns (PLANT_ID, SOURCE_KEY) remain non-floats.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dataset_name : str
        Human-readable dataset name.
    is_generation : bool
        True if generation data, False if weather data.
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Cleaned, properly typed DataFrame and an audit dictionary.
    """
    df_clean = df.copy()
    
    # 1. Parse DATE_TIME
    orig_dt_format = "DD-MM-YYYY HH:MM" if dataset_name == "plant_1_generation" else "YYYY-MM-DD HH:MM:SS"
    if dataset_name == "plant_1_generation":
        df_clean["DATE_TIME"] = pd.to_datetime(df_clean["DATE_TIME"], format="%d-%m-%Y %H:%M", errors="coerce")
    else:
        df_clean["DATE_TIME"] = pd.to_datetime(df_clean["DATE_TIME"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        
    nat_count = int(df_clean["DATE_TIME"].isna().sum())
    if nat_count > 0:
        raise ValueError(f"Encountered {nat_count} invalid timestamps in '{dataset_name}'.")
        
    # 2. Enforce strict numerical conversions on measurements
    if is_generation:
        numeric_cols = ["DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD"]
    else:
        numeric_cols = ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
        
    coerced_nans = {}
    for col in numeric_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
            coerced_count = int(df_clean[col].isna().sum())
            if coerced_count > 0:
                coerced_nans[col] = coerced_count
                
    # 3. Verify identifiers
    df_clean["PLANT_ID"] = df_clean["PLANT_ID"].astype("int64")
    df_clean["SOURCE_KEY"] = df_clean["SOURCE_KEY"].astype(str)
    
    audit = {
        "dataset_name": dataset_name,
        "original_dt_format": orig_dt_format,
        "standardized_dt_type": str(df_clean["DATE_TIME"].dtype),
        "nat_count": nat_count,
        "min_timestamp": str(df_clean["DATE_TIME"].min()),
        "max_timestamp": str(df_clean["DATE_TIME"].max()),
        "is_chronologically_sorted": bool(df_clean["DATE_TIME"].is_monotonic_increasing),
        "coerced_numeric_nans": coerced_nans,
        "final_dtypes": {c: str(d) for c, d in zip(df_clean.columns, df_clean.dtypes)}
    }
    return df_clean, audit


def analyze_outliers_and_invalids(
    df: pd.DataFrame, dataset_name: str = "Dataset", is_generation: bool = True
) -> pd.DataFrame:
    """
    Compute IQR bounds, outlier counts, and physical validity checks (negatives, zeros).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with standardized data types.
    dataset_name : str
        Human-readable dataset name.
    is_generation : bool
        True if generation data, False if weather data.
        
    Returns
    -------
    pd.DataFrame
        Summary table detailing IQR statistics, outlier percentages, and invalid counts.
    """
    if is_generation:
        numeric_cols = ["DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD"]
    else:
        numeric_cols = ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
        
    records = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = df[col]
        total_count = len(series)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        low_outliers = int((series < lower_bound).sum())
        high_outliers = int((series > upper_bound).sum())
        total_outliers = low_outliers + high_outliers
        outlier_pct = round((total_outliers / total_count) * 100, 2)
        
        neg_count = int((series < 0).sum())
        zero_count = int((series == 0).sum())
        zero_pct = round((zero_count / total_count) * 100, 2)
        
        records.append({
            "dataset": dataset_name,
            "feature": col,
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_bound": round(lower_bound, 2),
            "upper_bound": round(upper_bound, 2),
            "iqr_outliers": total_outliers,
            "iqr_outlier_pct": outlier_pct,
            "negative_count": neg_count,
            "zero_count": zero_count,
            "zero_pct": zero_pct
        })
        
    return pd.DataFrame(records)


def clean_single_dataset(
    df: pd.DataFrame, dataset_name: str, is_generation: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run full cleaning pipeline for a single dataset:
    1. Check missing values.
    2. Check duplicates.
    3. Correct data types & standardize timestamps.
    4. Validate numerical bounds.
    """
    # 1. Missing values check
    df_step1, missing_audit = handle_missing_values(df, dataset_name)
    
    # 2. Duplicate handling
    df_step2, dup_audit = handle_duplicates(df_step1, dataset_name, is_generation=is_generation)
    
    # 3. Data type and timestamp correction
    df_clean, type_audit = correct_datatypes_and_timestamps(df_step2, dataset_name, is_generation=is_generation)
    
    summary = {
        "dataset_name": dataset_name,
        "rows_raw": len(df),
        "rows_clean": len(df_clean),
        "cols_count": len(df_clean.columns),
        "missing_removed": missing_audit["missing_before"],
        "duplicates_removed": dup_audit["rows_removed"],
        "timestamp_standardized": type_audit["standardized_dt_type"]
    }
    return df_clean, summary


def process_and_save_all(
    raw_dfs: Dict[str, pd.DataFrame], output_dir: Path
) -> Dict[str, pd.DataFrame]:
    """
    Clean all four datasets and save them to data/processed.
    
    Parameters
    ----------
    raw_dfs : Dict[str, pd.DataFrame]
        Raw datasets dictionary.
    output_dir : Path
        Target directory (data/processed).
        
    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary of cleaned DataFrames.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    file_mapping = {
        "plant_1_generation": ("cleaned_generation_plant1.csv", True),
        "plant_1_weather": ("cleaned_weather_plant1.csv", False),
        "plant_2_generation": ("cleaned_generation_plant2.csv", True),
        "plant_2_weather": ("cleaned_weather_plant2.csv", False),
    }
    
    cleaned_dict = {}
    print("\n--- Processing and Saving Cleaned Datasets ---")
    for key, (filename, is_gen) in file_mapping.items():
        raw_df = raw_dfs[key]
        clean_df, audit = clean_single_dataset(raw_df, key, is_generation=is_gen)
        
        target_path = output_dir / filename
        clean_df.to_csv(target_path, index=False)
        print(f"[SAVED] {filename} -> {len(clean_df):,} rows, {len(clean_df.columns)} columns at {target_path}")
        cleaned_dict[key] = clean_df
        
    return cleaned_dict




